import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

# Ensure NLTK corpora are downloaded silently
for corpus in ["punkt", "punkt_tab", "wordnet", "omw-1.4", "stopwords"]:
    try:
        nltk.download(corpus, quiet=True)
    except Exception:
        pass


class GovtSchemeNLPEngine:
    """
    Core NLP Pipeline for Government Schemes Chatbot:
    1. Text Normalization & Regex Cleaning
    2. Word Tokenization
    3. Selective Stop-word Removal (preserves question words)
    4. WordNet Lemmatization
    5. TF-IDF Feature Extraction (unigrams + bigrams)
    6. Logistic Regression Intent Classification + Cosine Similarity Semantic Search
    """

    def __init__(self, dataset_path: str = "data/schemes_dataset.json"):
        self.dataset_path = Path(dataset_path)
        self.data = self._load_dataset()
        self.schemes: List[Dict] = self.data["schemes"]
        self.intents: List[Dict] = self.data["intents"]
        self.scheme_by_id: Dict[str, Dict] = {s["id"]: s for s in self.schemes}

        self.lemmatizer = WordNetLemmatizer()
        # Retain interrogative words crucial for intent classification
        keep_words = {"what", "who", "how", "where", "when", "which", "why", "can", "am", "if", "not", "no"}
        try:
            self.stop_words = set(stopwords.words("english")) - keep_words
        except Exception:
            self.stop_words = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "and"}

        # Models
        self.intent_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.intent_classifier = LogisticRegression(C=5.0, max_iter=1000, random_state=42)
        self.scheme_vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.scheme_matrix = None

        self._train_models()

    def _load_dataset(self) -> Dict:
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def preprocess_text(self, text: str) -> str:
        """Applies lowercasing, normalization, tokenization, stop-word filtering, and lemmatization."""
        text = text.lower().strip()
        # Normalize common scheme abbreviations
        text = text.replace("pm-kisan", "pm kisan").replace("pm-jay", "pmjay")
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        try:
            tokens = nltk.word_tokenize(text)
        except Exception:
            tokens = text.split()

        cleaned_tokens = []
        for token in tokens:
            if token not in self.stop_words and len(token) > 1:
                try:
                    lemma = self.lemmatizer.lemmatize(token)
                except Exception:
                    lemma = token
                cleaned_tokens.append(lemma)

        return " ".join(cleaned_tokens)

    def _build_training_corpus(self) -> Tuple[List[str], List[str]]:
        """Builds labeled training data combining general intents and scheme-specific utterances."""
        X_texts: List[str] = []
        y_labels: List[str] = []

        for intent in self.intents:
            tag = intent["intent_tag"]
            for pattern in intent["patterns"]:
                X_texts.append(self.preprocess_text(pattern))
                y_labels.append(tag)

        # Augment training corpus with scheme-specific generated patterns
        for scheme in self.schemes:
            name = scheme["name"]
            aliases = scheme["aliases"]
            for alias in aliases[:3]:
                X_texts.append(self.preprocess_text(f"tell me about {alias}"))
                y_labels.append("scheme_overview")

                X_texts.append(self.preprocess_text(f"who is eligible for {alias}"))
                y_labels.append("eligibility")

                X_texts.append(self.preprocess_text(f"what are the benefits of {alias}"))
                y_labels.append("benefits")

                X_texts.append(self.preprocess_text(f"what documents are required for {alias}"))
                y_labels.append("documents")

                X_texts.append(self.preprocess_text(f"how can i apply for {alias}"))
                y_labels.append("application_process")

                X_texts.append(self.preprocess_text(f"how to check status of {alias}"))
                y_labels.append("status_and_issues")

            X_texts.append(self.preprocess_text(f"explain {name}"))
            y_labels.append("scheme_overview")

        return X_texts, y_labels

    def _train_models(self) -> None:
        """Trains the intent classifier and builds semantic TF-IDF vectors for every scheme."""
        X_texts, y_labels = self._build_training_corpus()
        X_tfidf = self.intent_vectorizer.fit_transform(X_texts)
        self.intent_classifier.fit(X_tfidf, y_labels)

        # Build rich semantic documents for each government scheme
        scheme_docs = []
        for s in self.schemes:
            doc = " ".join([
                s["name"],
                " ".join(s["aliases"]),
                s["category"],
                " ".join(s["target_groups"]),
                s["purpose"],
                " ".join(s["eligibility"]),
                " ".join(s["benefits"]),
            ])
            scheme_docs.append(self.preprocess_text(doc))

        self.scheme_matrix = self.scheme_vectorizer.fit_transform(scheme_docs)

    def identify_scheme(self, query_en: str, active_scheme_id: Optional[str] = None) -> Tuple[Optional[Dict], float, bool]:
        """
        Identifies which government scheme the user is asking about using:
        1. Exact/Alias lexical matching
        2. TF-IDF + Cosine Similarity semantic retrieval
        3. Conversational context fallback (for follow-up questions)
        Returns: (matched_scheme_dict, similarity_score, used_context_flag)
        """
        norm_query = query_en.lower().replace("-", " ")

        # 1. Direct alias match (highest precision)
        for scheme in self.schemes:
            for alias in scheme["aliases"]:
                if re.search(rf"\b{re.escape(alias.lower())}\b", norm_query):
                    return scheme, 1.0, False

        # 2. Semantic similarity match via TF-IDF Cosine Similarity
        processed_query = self.preprocess_text(query_en)
        if processed_query:
            q_vec = self.scheme_vectorizer.transform([processed_query])
            similarities = cosine_similarity(q_vec, self.scheme_matrix)[0]
            best_idx = int(np.argmax(similarities))
            best_score = float(similarities[best_idx])

            if best_score >= 0.22:
                return self.schemes[best_idx], best_score, False

        # 3. Context-aware fallback: use active scheme from previous turn
        if active_scheme_id and active_scheme_id in self.scheme_by_id:
            return self.scheme_by_id[active_scheme_id], 0.50, True

        return None, 0.0, False

    def find_schemes_by_group(self, query_en: str) -> List[Dict]:
        """Finds matching schemes when a user asks broadly (e.g., 'schemes for students' or 'women')."""
        q_lower = query_en.lower()
        group_keywords = {
            "student": ["student", "students", "scholarship", "college", "school", "study", "education"],
            "farmer": ["farmer", "farmers", "agriculture", "kisan", "crop", "farming"],
            "women": ["women", "woman", "girl", "daughter", "female", "lady", "ladies"],
            "business": ["business", "loan", "employment", "startup", "entrepreneur", "shop", "self employed"],
            "health": ["health", "hospital", "medical", "treatment", "insurance", "doctor"],
            "housing": ["house", "housing", "home", "awas", "shelter"],
        }

        matched_groups = set()
        for group, keywords in group_keywords.items():
            if any(re.search(rf"\b{kw}\b", q_lower) for kw in keywords):
                matched_groups.add(group)

        if not matched_groups:
            return self.schemes

        results = []
        for s in self.schemes:
            if any(g in s["target_groups"] for g in matched_groups):
                results.append(s)
        return results if results else self.schemes

    def predict_intent(self, query_en: str) -> Tuple[str, float]:
        """Predicts user intent and confidence score."""
        processed = self.preprocess_text(query_en)
        if not processed:
            return "greeting", 0.50

        vec = self.intent_vectorizer.transform([processed])
        probs = self.intent_classifier.predict_proba(vec)[0]
        best_idx = int(np.argmax(probs))
        return str(self.intent_classifier.classes_[best_idx]), float(probs[best_idx])

    def analyze_query(self, query_en: str, active_scheme_id: Optional[str] = None) -> Dict:
        """Runs full NLP analysis and returns structured metadata for response generation."""
        intent, intent_conf = self.predict_intent(query_en)
        scheme, scheme_score, used_context = self.identify_scheme(query_en, active_scheme_id)

        # Override intent if user explicitly asks 'how to apply' with a specific scheme
        q_lower = query_en.lower()
        if "how" in q_lower and ("apply" in q_lower or "register" in q_lower) and scheme is not None:
            intent = "application_process"
        elif any(w in q_lower for w in ["document", "documents", "certificate", "papers", "id proof"]):
            intent = "documents"
        elif any(w in q_lower for w in ["eligib", "who can apply", "qualify", "criteria"]):
            intent = "eligibility"
        elif any(w in q_lower for w in ["benefit", "money", "amount", "subsidy", "how much"]):
            intent = "benefits"
        elif any(w in q_lower for w in ["status", "reject", "rejected", "problem", "track", "helpline"]):
            intent = "status_and_issues"

        return {
            "preprocessed_text": self.preprocess_text(query_en),
            "intent": intent,
            "intent_confidence": round(intent_conf, 3),
            "matched_scheme": scheme,
            "scheme_similarity": round(scheme_score, 3),
            "used_context": used_context,
        }