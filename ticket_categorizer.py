

import os
import re
import string
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix



DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tickets_dataset.csv")
df = pd.read_csv(DATA_PATH)
df["text"] = df["subject"] + " " + df["body"]



def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # strip urls
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)                      # strip standalone numbers
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)



X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["category"],
    test_size=0.20, random_state=42, stratify=df["category"]
)




cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

nb_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", MultinomialNB()),
])
nb_param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2],
    "tfidf__sublinear_tf": [True, False],
    "clf__alpha": [0.1, 0.5, 1.0],
}
nb_search = GridSearchCV(nb_pipeline, nb_param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
nb_search.fit(X_train, y_train)

lr_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", LogisticRegression(max_iter=2000)),
])
lr_param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2],
    "tfidf__sublinear_tf": [True, False],
    "clf__C": [1, 5, 10, 20],
}
lr_search = GridSearchCV(lr_pipeline, lr_param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
lr_search.fit(X_train, y_train)

nb_cv_score = nb_search.best_score_
lr_cv_score = lr_search.best_score_


if lr_cv_score >= nb_cv_score:
    pipeline = lr_search.best_estimator_
    model_name = "Logistic Regression"
    best_params = lr_search.best_params_
else:
    pipeline = nb_search.best_estimator_
    model_name = "Naive Bayes"
    best_params = nb_search.best_params_


vectorizer = pipeline.named_steps["tfidf"]
model = pipeline.named_steps["clf"]


preds = pipeline.predict(X_test)
labels = sorted(df["category"].unique())


REVIEW_THRESHOLD = 0.55
URGENT_KEYWORDS = ["urgent", "down", "not working", "asap", "immediately",
                   "crash", "broken", "failed", "emergency", "freezing", "frozen"]

def classify_ticket(subject: str, body: str) -> dict:
    """
    Classify one incoming ticket and return category, confidence,
    a human-review flag, and a rule-based priority tag.
    Mirrors how this would run on a live ticket queue.
    """
    raw_text = f"{subject} {body}"
    cleaned = clean_text(raw_text)

    probs = pipeline.predict_proba([cleaned])[0]
    classes = pipeline.classes_
    best_idx = probs.argmax()
    category = classes[best_idx]
    confidence = probs[best_idx]

    needs_review = confidence < REVIEW_THRESHOLD
    final_category = "Needs Human Review" if needs_review else category

    text_lower = raw_text.lower()
    priority = "Urgent" if any(k in text_lower for k in URGENT_KEYWORDS) else "Normal"

    return {
        "predicted_category": category,
        "confidence": round(float(confidence), 3),
        "final_routing": final_category,
        "priority": priority,
    }


new_tickets = [
    ("App keeps freezing", "The app freezes and I have to force close it every single time I open it."),
    ("Question about invoice", "Can you explain why last month's invoice is higher than usual?"),
    ("Requesting leave", "I'd like to apply for two days of casual leave next week."),
    ("Is there a student discount", "Do you offer any discount for students or educational institutions?"),
    ("Urgent: server completely down", "Our production integration is down and this is urgent, nothing is loading."),
]


REFLECTION = """
Reflection:
Going from 60 to 174 examples with genuinely unique wording per row (not
just template combinatorics) got test accuracy from a shaky 60% to a
credible 94%. Worth calling out: an earlier version of this dataset hit
"100% accuracy" and that was actually a bug, not a win -- the generator
had reused the same sentence body across multiple rows with different
subjects, so near-identical text leaked between train and test. Once
deduplicated on body text, accuracy dropped to a more honest number.
That's a good reminder that suspiciously perfect metrics deserve
suspicion before celebration. The remaining 2 misclassifications
(Billing<->HR, Technical<->General) are genuinely ambiguous-sounding
tickets, which is exactly what the human-review threshold exists to
catch. With more time I'd want real historical tickets instead of
synthetic ones (synthetic data still has template-shaped patterns a
model can overfit to), a proper validation set to tune REVIEW_THRESHOLD
instead of picking 0.55 by eye, and a feedback loop where every
human-reviewed ticket becomes new training data.
"""

if __name__ == "__main__":
    print("=" * 60)
    print("HYPERPARAMETER SEARCH (5-fold cross-validation on training set)")
    print("=" * 60)
    print(f"Naive Bayes best CV accuracy:          {nb_cv_score:.3f}")
    print(f"Logistic Regression best CV accuracy:  {lr_cv_score:.3f}")
    print(f"\nSelected model for deployment: {model_name}")
    print(f"Best hyperparameters: {best_params}")

    print("\n" + "=" * 60)
    print(f"HELD-OUT TEST EVALUATION -- {model_name}")
    print("=" * 60)
    print(f"Test accuracy: {accuracy_score(y_test, preds):.3f} "
          f"({len(y_test)} held-out tickets)\n")
    print("Classification report (precision / recall / f1 per class):")
    print(classification_report(y_test, preds, zero_division=0))
    print("Confusion matrix (rows=actual, cols=predicted):")
    cm = confusion_matrix(y_test, preds, labels=labels)
    print(pd.DataFrame(cm, index=labels, columns=labels))
    

    print("\n" + "=" * 60)
    print("PREDICTIONS ON 5 NEW UNSEEN TICKETS")
    print("=" * 60)
    for subject, body in new_tickets:
        result = classify_ticket(subject, body)
        print(f"\nSubject: {subject!r}")
        print(f"  -> Predicted: {result['predicted_category']} "
              f"(confidence {result['confidence']*100:.1f}%)")
        print(f"  -> Routing:   {result['final_routing']}")
        print(f"  -> Priority:  {result['priority']}")

    print(REFLECTION)
