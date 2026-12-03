import threading
import time
import uuid
from collections import OrderedDict
from difflib import SequenceMatcher
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from sentence_transformers import SentenceTransformer
from werkzeug.utils import secure_filename

from utils.pdf_extractor import extract_pdf_text

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

# Modified pairs below this similarity are really a different sentence,
# so they are reported as Deleted + Added instead of Modified.
MODIFIED_THRESHOLD = 30

# Chatbot settings
CHAT_TTL = 60 * 60        # keep a comparison's chat data for 1 hour
CHAT_MAX_SESSIONS = 50    # max comparisons kept in memory
CHAT_MIN_SCORE = 0.30     # minimum semantic match to count as relevant
CHAT_TOP_K = 2            # passages returned per PDF
CHANGE_WORDS = (
    # Core change detection
    "change", "changes", "changed", "changing",
    "difference", "differences", "differ", "different",
    "discrepancy", "discrepancies", "variation", "variations",
    "deviation", "deviations", "distinction", "distinctions",

    # Addition
    "add", "adds", "added", "adding",
    "addition", "additions", "insert", "inserted",
    "insertion", "introduced", "newly added",
    "new feature", "new functionality",

    # Removal
    "remove", "removes", "removed", "removing",
    "removal", "deletion", "delete", "deleted",
    "excluded", "eliminated", "dropped",
    "missing", "no longer present",

    # Modification
    "modify", "modified", "modification",
    "alter", "altered", "alteration",
    "adjust", "adjusted", "adjustment",
    "edit", "edited", "editing",
    "revised", "revision", "rewritten",
    "restructured", "refactored", "transformed",

    # Updates and improvements
    "update", "updated", "updates", "updating",
    "upgrade", "upgraded", "enhancement",
    "enhanced", "improvement", "improved",
    "optimized", "optimization", "refinement",
    "patched", "patch", "bug fix", "fixed",
    "corrected", "correction",

    # Version control
    "version", "versions", "version history",
    "version comparison", "version difference",
    "previous version", "latest version",
    "current version", "old version",
    "new version", "release", "released",
    "rollback", "reverted", "deprecated",
    "backward compatibility",

    # Comparison terminology
    "compare", "compares", "compared", "comparing",
    "comparison", "comparative", "versus", "vs",
    "contrast", "contrasting", "side by side",
    "before and after", "baseline comparison",
    "cross comparison", "direct comparison",

    # Change tracking
    "change tracking", "track changes",
    "change detection", "detect changes",
    "change history", "change log", "changelog",
    "audit trail", "revision history",
    "modification history", "activity history",
    "difference report", "diff report",
    "change summary", "change analysis",

    # Before / after indicators
    "before", "after", "previously",
    "formerly", "currently", "now",
    "earlier", "recently", "newly",
    "originally", "latest", "outdated",

    # Difference analysis
    "mismatch", "mismatches", "inconsistency",
    "inconsistencies", "conflict", "conflicts",
    "identical", "unchanged", "unmodified",
    "equivalent", "non-equivalent",
    "added or removed", "what changed",
    "what has changed", "what's changed",
    "what's new", "whats new",
    "what is different", "what is the difference",
    "show differences", "find differences",
    "highlight differences", "identify changes",
    "list modifications", "summarize changes",

    # Technical / code comparison
    "diff", "diffs", "git diff",
    "commit", "commits", "merge",
    "merged", "branch", "commit history",
    "code changes", "source changes",
    "configuration changes", "schema changes",
    "api changes", "breaking changes",
    "dependency changes", "file changes",
    "line changes", "structural changes",
)

_model = None
_ml = None  # (tfidf vectorizer, classifier) or False if unavailable
_chats = OrderedDict()
_chats_lock = threading.Lock()


# ----------------------------------------------------------------- models
def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _model


def embed(lines):
    """Normalised sentence embeddings as a numpy array (n, dim)."""
    if not lines:
        return np.zeros((0, 384), dtype=np.float32)
    return np.asarray(
        get_model().encode(lines, normalize_embeddings=True, batch_size=64)
    )


def get_ml():
    """Load the TF-IDF + RandomForest change classifier once."""
    global _ml
    if _ml is None:
        try:
            vec = joblib.load(BASE_DIR / "models" / "tfidf_vectorizer.pkl")
            clf = joblib.load(BASE_DIR / "models" / "ml_model.pkl")
            _ml = (vec, clf)
        except Exception:
            app.logger.exception("Could not load ML model files")
            _ml = False
    return _ml or None


def add_ml_predictions(changes):
    """Attach the RandomForest's predicted label and confidence to each
    change. Input text is the old and new text joined together."""
    ml = get_ml()
    if not ml or not changes:
        return False
    vec, clf = ml
    texts = [f"{c['old']} {c['new']}".strip() for c in changes]
    probs = clf.predict_proba(vec.transform(texts))
    for c, p in zip(changes, probs):
        i = p.argmax()
        c["ml_label"] = str(clf.classes_[i]).capitalize()
        c["ml_confidence"] = round(float(p[i]) * 100, 1)
    return True


# ------------------------------------------------------------- comparison
def pair_similarity(list_a, list_b):
    """Cosine similarity (0-100) for each aligned pair, in one batch."""
    if not list_a:
        return []
    scores = (embed(list_a) * embed(list_b)).sum(axis=1)
    return [round(max(0.0, min(1.0, float(s))) * 100, 2) for s in scores]


def document_similarity(old_emb, new_emb):
    """Whole-document similarity from the mean of all paragraph embeddings
    (the model truncates long inputs, so the full text can't be embedded)."""
    if len(old_emb) == 0 or len(new_emb) == 0:
        return 0.0
    a, b = old_emb.mean(axis=0), new_emb.mean(axis=0)
    score = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    return round(max(0.0, min(1.0, score)) * 100, 2)


def make(kind, old="", new="", similarity=0):
    return {"type": kind, "old": old, "new": new, "similarity": similarity}


def compare_texts(old_text, new_text):
    old_lines = [x.strip() for x in old_text.splitlines() if x.strip()]
    new_lines = [x.strip() for x in new_text.splitlines() if x.strip()]

    old_emb, new_emb = embed(old_lines), embed(new_lines)

    matcher = SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    changes = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        old_part = old_lines[i1:i2]
        new_part = new_lines[j1:j2]

        if tag == "equal":
            changes += [make("Unchanged", l, l, 100) for l in old_part]

        elif tag == "replace":
            count = min(len(old_part), len(new_part))
            # reuse the embeddings computed above (no second model pass)
            scores = (old_emb[i1:i1 + count] * new_emb[j1:j1 + count]).sum(axis=1)

            for o, n, s in zip(old_part, new_part, scores):
                s = round(max(0.0, min(1.0, float(s))) * 100, 2)
                if s >= MODIFIED_THRESHOLD:
                    changes.append(make("Modified", o, n, s))
                else:
                    changes.append(make("Deleted", o))
                    changes.append(make("Added", "", n))

            changes += [make("Deleted", l) for l in old_part[count:]]
            changes += [make("Added", "", l) for l in new_part[count:]]

        elif tag == "delete":
            changes += [make("Deleted", l) for l in old_part]

        elif tag == "insert":
            changes += [make("Added", "", l) for l in new_part]

    ml_used = add_ml_predictions(changes)
    ml_agree = sum(c.get("ml_label") == c["type"] for c in changes)

    count_of = lambda kind: sum(c["type"] == kind for c in changes)
    modified, added, deleted = (
        count_of("Modified"), count_of("Added"), count_of("Deleted")
    )

    return {
        "changes": changes,
        "total": modified + added + deleted,  # real changes only
        "unchanged": count_of("Unchanged"),
        "modified": modified,
        "added": added,
        "deleted": deleted,
        "ml_used": ml_used,
        "ml_agree": ml_agree,
        "document_similarity": document_similarity(old_emb, new_emb),
        # data kept for the chatbot (removed again before rendering)
        "_index": {
            "old_lines": old_lines, "old_emb": old_emb,
            "new_lines": new_lines, "new_emb": new_emb,
        },
    }


# ---------------------------------------------------------------- chatbot
def save_chat(index):
    """Store a comparison's text + embeddings and return its chat id."""
    chat_id = uuid.uuid4().hex
    now = time.time()
    with _chats_lock:
        for key in [k for k, v in _chats.items() if now - v["ts"] > CHAT_TTL]:
            del _chats[key]
        _chats[chat_id] = {**index, "ts": now}
        while len(_chats) > CHAT_MAX_SESSIONS:
            _chats.popitem(last=False)
    return chat_id


def get_chat(chat_id):
    with _chats_lock:
        chat = _chats.get(chat_id)
        if chat and time.time() - chat["ts"] <= CHAT_TTL:
            chat["ts"] = time.time()
            _chats.move_to_end(chat_id)
            return chat
        _chats.pop(chat_id, None)
    return None


def clip(text, limit=500):
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


def summarize_changes(chat):
    changes = chat["changes"]
    if not changes:
        return {"answer": "The two PDFs have identical text.", "sources": []}

    counts = {k: sum(c["type"] == k for c in changes)
              for k in ("Modified", "Added", "Deleted")}
    shown = changes[:8]
    sources = []
    for c in shown:
        if c["type"] == "Modified":
            text = f"Old: {clip(c['old'], 250)}\nNew: {clip(c['new'], 250)}"
        else:
            text = clip(c["old"] or c["new"])
        sources.append({"label": c["type"], "text": text})

    answer = (f"I found {len(changes)} changes: {counts['Modified']} modified, "
              f"{counts['Added']} added, {counts['Deleted']} deleted.")
    if len(changes) > len(shown):
        answer += f" Here are the first {len(shown)}; see Detailed Comparison for all."
    return {"answer": answer, "sources": sources}


def answer_question(chat, question):
    """Answer from both PDFs: best matching passages from each one."""
    question = question.strip()
    if not question:
        return {"answer": "Please type a question.", "sources": []}

    if any(w in question.lower() for w in CHANGE_WORDS):
        return summarize_changes(chat)

    q = embed([question])[0]
    sources = []
    for label, lines, emb in (
        ("Old PDF", chat["old_lines"], chat["old_emb"]),
        ("New PDF", chat["new_lines"], chat["new_emb"]),
    ):
        if len(lines) == 0:
            continue
        scores = emb @ q
        for i in np.argsort(scores)[::-1][:CHAT_TOP_K]:
            if scores[i] >= CHAT_MIN_SCORE:
                sources.append({
                    "label": f"{label} ({float(scores[i]) * 100:.0f}% match)",
                    "text": clip(lines[i]),
                })

    if not sources:
        return {
            "answer": "I couldn't find anything about that in either PDF. "
                      "Try different words.",
            "sources": [],
        }
    return {"answer": "Here is what the two PDFs say about that:",
            "sources": sources}


# ----------------------------------------------------------------- routes
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/compare", methods=["POST"])
def compare():
    old_file = request.files.get("old_pdf")
    new_file = request.files.get("new_pdf")

    if not old_file or not new_file or not old_file.filename \
            or not new_file.filename:
        return render_template("index.html",
                               error="Please select both PDF files.")

    if not old_file.filename.lower().endswith(".pdf") or \
       not new_file.filename.lower().endswith(".pdf"):
        return render_template("index.html",
                               error="Only PDF files are allowed.")

    old_name = secure_filename(old_file.filename) or "old.pdf"
    new_name = secure_filename(new_file.filename) or "new.pdf"
    old_path = UPLOAD_FOLDER / f"{uuid.uuid4().hex}_{old_name}"
    new_path = UPLOAD_FOLDER / f"{uuid.uuid4().hex}_{new_name}"

    try:
        old_file.save(old_path)
        new_file.save(new_path)

        old_text = extract_pdf_text(str(old_path))
        new_text = extract_pdf_text(str(new_path))

        if not old_text.strip() or not new_text.strip():
            return render_template(
                "index.html",
                error="No selectable text found. Scanned PDFs need OCR.")

        result = compare_texts(old_text, new_text)

        chat_index = result.pop("_index")
        chat_index["changes"] = [c for c in result["changes"]
                                 if c["type"] != "Unchanged"]
        chat_id = save_chat(chat_index)

        return render_template("result.html", result=result, chat_id=chat_id,
                               old_filename=old_name, new_filename=new_name)

    except Exception as e:
        app.logger.exception("Comparison failed")
        return render_template("index.html",
                               error=f"Comparison failed: {e}")

    finally:
        for path in (old_path, new_path):
            path.unlink(missing_ok=True)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    session = get_chat(str(data.get("chat_id", "")))
    if session is None:
        return jsonify({
            "answer": "This chat has expired. Please compare the PDFs again.",
            "sources": [],
        }), 404

    question = str(data.get("question", ""))[:500]
    try:
        return jsonify(answer_question(session, question))
    except Exception:
        app.logger.exception("Chat failed")
        return jsonify({"answer": "Sorry, something went wrong.",
                        "sources": []}), 500


@app.errorhandler(413)
def too_large(error):
    return render_template(
        "index.html",
        error="Files are too large. Maximum total upload size is 20 MB."
    ), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)
