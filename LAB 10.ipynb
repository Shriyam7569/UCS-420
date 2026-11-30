# UCS420 – Lab Assignment 10
# Healthcare Cognitive Assistant
#
# Odd roll number  -> Diabetes Care Information Assistant
# Even roll number -> Heart Health Information Assistant
#
# The assistant understands a user query, identifies its intent, applies
# reasoning rules, retrieves information from a knowledge base and
# generates a response.
#
# Install (Colab already has most of these):
# pip install nltk scikit-learn pandas matplotlib


import re
import nltk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)


ROLL_NO = int(input("Enter your roll number: ").strip())

if ROLL_NO % 2 == 1:
    DOMAIN = "diabetes"
    TITLE = "Diabetes Care Information Assistant"
else:
    DOMAIN = "heart"
    TITLE = "Heart Health Information Assistant"

print(f"\nRoll number {ROLL_NO} is {'odd' if ROLL_NO % 2 else 'even'} -> {TITLE}")


# Q1. Labelled corpus (at least 40 queries across 5 or more intents)
#
# Each domain has 6 intents with 12 queries each = 72 labelled queries.

DIABETES_CORPUS = {
    "symptoms": [
        "What are the symptoms of diabetes?",
        "What are the early signs of high blood sugar?",
        "Why do I feel thirsty all the time and urinate often?",
        "Can diabetes cause blurred vision and tiredness?",
        "How do I know if I have diabetes?",
        "What are the warning signs of type 2 diabetes?",
        "Is frequent urination a symptom of diabetes?",
        "Why do my wounds heal slowly, is it diabetes?",
        "What symptoms does low blood sugar cause?",
        "I am always tired and thirsty, could it be sugar?",
        "Does losing weight suddenly mean diabetes?",
        "What are the signs of type 1 diabetes in children?",
    ],
    "diet": [
        "What should a diabetic person eat?",
        "Which foods should I avoid with diabetes?",
        "Can a diabetic eat rice and roti?",
        "Is fruit safe to eat for diabetes patients?",
        "What is a good diet plan for diabetes?",
        "Can I eat sweets or sugar if I am diabetic?",
        "Which breakfast is healthy for diabetics?",
        "How many carbohydrates should a diabetic eat?",
        "Are low glycemic index foods good for diabetes?",
        "Is jaggery or honey better than sugar for diabetics?",
        "What snacks can a diabetic have?",
        "Should diabetics avoid potatoes and white bread?",
    ],
    "medication": [
        "What medicines are used to treat diabetes?",
        "How does metformin work?",
        "When should I take insulin?",
        "What are the side effects of diabetes medicine?",
        "Is insulin injection necessary for type 2 diabetes?",
        "Can I stop my diabetes tablets if sugar is normal?",
        "What happens if I miss a dose of my diabetes medication?",
        "How should insulin be stored?",
        "What types of insulin are available?",
        "Do diabetes tablets have to be taken with food?",
        "Can I change my insulin dose on my own?",
        "What are newer drugs for type 2 diabetes?",
    ],
    "monitoring": [
        "How often should I check my blood sugar?",
        "What is a normal blood sugar level?",
        "What is the HbA1c test?",
        "How do I use a glucometer?",
        "What should my fasting sugar reading be?",
        "What is a good sugar level after meals?",
        "How often should I get my HbA1c tested?",
        "What is continuous glucose monitoring?",
        "When is the best time to test blood glucose?",
        "My sugar reading is 180 after lunch, is that high?",
        "Which sugar test is more accurate, fasting or HbA1c?",
        "How do I keep a record of my glucose readings?",
    ],
    "exercise": [
        "Is exercise good for diabetes?",
        "What exercises should a diabetic do?",
        "How much should a diabetic walk every day?",
        "Can yoga help control blood sugar?",
        "Is it safe to go to the gym with diabetes?",
        "How does physical activity lower blood sugar?",
        "Should I eat before working out if I am diabetic?",
        "Can weight training help with diabetes?",
        "How many minutes of activity per week are recommended for diabetics?",
        "Does jogging reduce sugar levels?",
        "What workout is safe for an older diabetic?",
        "Can cycling help manage type 2 diabetes?",
    ],
    "complications": [
        "What are the complications of diabetes?",
        "Can diabetes damage the kidneys?",
        "How does diabetes affect the eyes?",
        "What is diabetic neuropathy?",
        "Why do diabetics need foot care?",
        "Can diabetes cause heart disease?",
        "What is diabetic retinopathy?",
        "How can I prevent long term diabetes problems?",
        "Why do diabetics get numbness in their feet?",
        "Does diabetes cause kidney failure?",
        "Why do diabetics lose sensation in their legs?",
        "Can high sugar lead to blindness?",
    ],
}

HEART_CORPUS = {
    "symptoms": [
        "What are the symptoms of heart disease?",
        "What are the warning signs of a heart attack?",
        "Why do I feel breathless when climbing stairs?",
        "Is chest discomfort a sign of heart problems?",
        "What does heart palpitation feel like?",
        "Can swelling in the legs be a heart symptom?",
        "What are the symptoms of heart failure?",
        "Are heart attack symptoms different in women?",
        "Why does my heart beat irregularly sometimes?",
        "Why do I get short of breath so easily?",
        "Is pain in the left arm a sign of heart trouble?",
        "Why do I feel dizzy and my heart is racing?",
    ],
    "diet": [
        "What foods are good for the heart?",
        "Which foods should I avoid for heart health?",
        "How much salt is safe for heart patients?",
        "Is ghee or oil bad for the heart?",
        "What is a heart healthy diet plan?",
        "Can eating nuts improve heart health?",
        "Are eggs safe for people with heart disease?",
        "Which cooking oil is best for the heart?",
        "Does reducing sugar help my heart?",
        "Is red meat bad for the heart?",
        "What should I eat to lower cholesterol?",
        "Are fried snacks harmful for heart patients?",
    ],
    "medication": [
        "What medicines are used for heart disease?",
        "How does aspirin help the heart?",
        "What are statins used for?",
        "What are the side effects of blood pressure medicine?",
        "What do beta blockers do?",
        "Can I stop my heart tablets if I feel fine?",
        "What happens if I miss a dose of my heart medication?",
        "Why are blood thinners prescribed?",
        "When should I take my cholesterol medicine?",
        "What are the side effects of statins?",
        "Can I take painkillers with my heart medicines?",
        "What is nitroglycerin used for?",
    ],
    "risk_factors": [
        "What causes heart disease?",
        "Does smoking increase the risk of heart attack?",
        "Is high blood pressure a risk for the heart?",
        "Can high cholesterol cause heart problems?",
        "Does family history affect heart disease risk?",
        "Can stress lead to heart disease?",
        "Is obesity a risk factor for heart disease?",
        "Does diabetes increase heart risk?",
        "Who is at higher risk of heart attack?",
        "Does drinking alcohol harm the heart?",
        "Can lack of sleep cause heart problems?",
        "Are young people at risk of heart attack?",
    ],
    "exercise": [
        "Is exercise good for the heart?",
        "What exercises are best for heart health?",
        "How much should I walk daily for a healthy heart?",
        "Can yoga help heart patients?",
        "Is it safe to lift weights with heart disease?",
        "How many minutes of cardio per week are recommended?",
        "Can I exercise after a heart attack?",
        "Does running strengthen the heart?",
        "What is cardiac rehabilitation?",
        "Is swimming good for the heart?",
        "How intense should my workout be for heart health?",
        "Can climbing stairs strengthen my heart?",
    ],
    "tests": [
        "What tests are done to check the heart?",
        "What is an ECG test?",
        "What does an echocardiogram show?",
        "What is a treadmill test?",
        "What is a lipid profile test?",
        "What is an angiography?",
        "How often should I check my cholesterol?",
        "What is a normal blood pressure reading?",
        "Why would a doctor order a troponin test?",
        "What is a stress test for the heart?",
        "What does a high LDL value mean in my report?",
        "Do I need a heart checkup every year?",
    ],
}

CORPUS = DIABETES_CORPUS if DOMAIN == "diabetes" else HEART_CORPUS

corpus_df = pd.DataFrame(
    [(query, intent) for intent, queries in CORPUS.items() for query in queries],
    columns=["query", "intent"]
)

print("\nQ1. Labelled corpus")
print("Total queries:", len(corpus_df))
print("Number of intents:", corpus_df["intent"].nunique())
print(corpus_df["intent"].value_counts().to_string())
print(corpus_df.head(10).to_string(index=False))


# Q2. Hierarchical taxonomy (4 major categories, 2 subcategories each)
#
# Each subcategory points to the intent that serves it.

DIABETES_TAXONOMY = {
    "Diabetes Care": {
        "Understanding Diabetes": {
            "Symptoms and Signs": "symptoms",
            "Low Blood Sugar (Hypoglycaemia)": "symptoms",
        },
        "Lifestyle Management": {
            "Diet and Nutrition": "diet",
            "Exercise and Physical Activity": "exercise",
        },
        "Treatment": {
            "Oral Medicines": "medication",
            "Insulin Therapy": "medication",
        },
        "Monitoring and Complications": {
            "Blood Sugar Monitoring": "monitoring",
            "Long-term Complications": "complications",
        },
    }
}

HEART_TAXONOMY = {
    "Heart Health": {
        "Understanding Heart Disease": {
            "Symptoms and Warning Signs": "symptoms",
            "Risk Factors": "risk_factors",
        },
        "Lifestyle Management": {
            "Heart-healthy Diet": "diet",
            "Exercise and Cardiac Rehab": "exercise",
        },
        "Treatment": {
            "Heart Medicines": "medication",
            "Blood Pressure and Cholesterol Control": "medication",
        },
        "Diagnosis": {
            "Heart Tests (ECG, Echo, TMT)": "tests",
            "Blood Tests and Readings": "tests",
        },
    }
}

TAXONOMY = DIABETES_TAXONOMY if DOMAIN == "diabetes" else HEART_TAXONOMY


def print_taxonomy(tree, level=0):
    for name, child in tree.items():
        if isinstance(child, dict):
            print("    " * level + "- " + name)
            print_taxonomy(child, level + 1)
        else:
            print("    " * level + f"- {name}  [intent: {child}]")


print("\nQ2. Hierarchical taxonomy")
print_taxonomy(TAXONOMY)


# Q3. Domain concepts (at least 8) and relationships (at least 10)

DIABETES_CONCEPTS = ["Diabetes", "Blood Glucose", "Insulin", "Pancreas", "Metformin",
                     "HbA1c", "Diet", "Exercise", "Hypoglycaemia", "Neuropathy",
                     "Retinopathy", "Kidney Disease"]

DIABETES_RELATIONS = [
    ("Pancreas", "produces", "Insulin"),
    ("Insulin", "lowers", "Blood Glucose"),
    ("Diabetes", "raises", "Blood Glucose"),
    ("Metformin", "treats", "Diabetes"),
    ("HbA1c", "measures", "Blood Glucose (3-month average)"),
    ("Diet", "controls", "Blood Glucose"),
    ("Exercise", "improves sensitivity to", "Insulin"),
    ("Insulin", "overdose can cause", "Hypoglycaemia"),
    ("Diabetes", "can lead to", "Neuropathy"),
    ("Diabetes", "can lead to", "Retinopathy"),
    ("Diabetes", "can lead to", "Kidney Disease"),
    ("Hypoglycaemia", "is a complication of", "Diabetes treatment"),
]

HEART_CONCEPTS = ["Heart Disease", "Heart Attack", "Blood Pressure", "Cholesterol",
                  "Smoking", "Statins", "Aspirin", "ECG", "Exercise", "Salt",
                  "Arteries", "Diabetes"]

HEART_RELATIONS = [
    ("Cholesterol", "builds up in", "Arteries"),
    ("Blocked Arteries", "cause", "Heart Attack"),
    ("Smoking", "increases risk of", "Heart Disease"),
    ("Blood Pressure", "when high, strains", "Heart"),
    ("Salt", "raises", "Blood Pressure"),
    ("Statins", "lower", "Cholesterol"),
    ("Aspirin", "prevents", "Blood Clots"),
    ("ECG", "detects", "Heart Attack"),
    ("Exercise", "strengthens", "Heart"),
    ("Diabetes", "increases risk of", "Heart Disease"),
    ("Heart Attack", "is a type of", "Heart Disease"),
]

CONCEPTS = DIABETES_CONCEPTS if DOMAIN == "diabetes" else HEART_CONCEPTS
RELATIONS = DIABETES_RELATIONS if DOMAIN == "diabetes" else HEART_RELATIONS

print("\nQ3. Domain concepts")
print(", ".join(CONCEPTS))
print(f"Total concepts: {len(CONCEPTS)}")

print("\nRelationships (subject --relation--> object)")
for subject, relation, obj in RELATIONS:
    print(f"  {subject} --{relation}--> {obj}")
print(f"Total relationships: {len(RELATIONS)}")


GENERIC_TERMS = {"diabetes", "heart", "heart disease", "diabetes treatment"}


def related_facts(text):
    """Return relationships whose subject or object (other than the general
    domain word itself) is mentioned in the text."""
    text = text.lower()
    facts = []
    for s, r, o in RELATIONS:
        terms = {s.lower(), o.lower().split(" (")[0]} - GENERIC_TERMS
        if any(term in text for term in terms):
            facts.append(f"{s} {r} {o}")
    return facts


# Q4. Preprocessing – lowercase, tokenization, stopword removal, lemmatization

STOP_WORDS = set(stopwords.words("english")) - {"not", "no", "after", "before"}
lemmatizer = WordNetLemmatizer()


def preprocess(text):
    text = text.lower()                                   # 1. lowercase
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = word_tokenize(text)                          # 2. tokenize
    tokens = [t for t in tokens if t not in STOP_WORDS]   # 3. remove stopwords
    tokens = [lemmatizer.lemmatize(lemmatizer.lemmatize(t), pos="v")
              for t in tokens]                            # 4. lemmatize
    return " ".join(tokens)


corpus_df["clean"] = corpus_df["query"].apply(preprocess)

print("\nQ4. Preprocessing examples")
for _, row in corpus_df.sample(5, random_state=1).iterrows():
    print(f"  {row['query']}\n    -> {row['clean']}")


# Q5. TF-IDF feature extraction and classifier training
#
# The corpus is small, so models are compared with 5-fold stratified
# cross-validation: every query is used for testing exactly once.

# Character n-grams (3 to 5 letters, inside word boundaries) work better than
# whole words on such short queries, e.g. "breath" and "breathless" share
# features. In 5-fold tests they beat word unigrams/bigrams.
def make_vectorizer():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)


vectorizer = make_vectorizer()
X_all = vectorizer.fit_transform(corpus_df["clean"])

print("\nQ5. TF-IDF")
print("Matrix shape (queries x features):", X_all.shape)
print("Vocabulary size (character 3- to 5-grams):", len(vectorizer.vocabulary_))

feature_names = vectorizer.get_feature_names_out()
example = X_all[0].toarray()[0]
top_idx = example.argsort()[::-1][:5]
print(f"Top TF-IDF terms for: '{corpus_df['query'][0]}'")
for i in top_idx:
    if example[i] > 0:
        print(f"  {feature_names[i]}: {example[i]:.3f}")

models = {
    "Naive Bayes": MultinomialNB(alpha=0.3),
    "Logistic Regression": LogisticRegression(C=10, max_iter=1000),
    "Linear SVM": LinearSVC(C=1.0),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
model_scores = []
for name, clf in models.items():
    pipe = make_pipeline(make_vectorizer(), clf)
    pred = cross_val_predict(pipe, corpus_df["clean"], corpus_df["intent"], cv=cv)
    model_scores.append({
        "Model": name,
        "Accuracy": round(accuracy_score(corpus_df["intent"], pred), 3),
        "Macro F1": round(f1_score(corpus_df["intent"], pred, average="macro"), 3),
    })

print("\nModel comparison (5-fold cross-validation)")
print(pd.DataFrame(model_scores).to_string(index=False))

# Logistic Regression is used in the assistant because it gives class
# probabilities, which the low-confidence rule needs.
classifier = LogisticRegression(C=10, max_iter=1000)


# Q6. Evaluation – accuracy, precision, recall, F1-score, confusion matrix

pipe = make_pipeline(make_vectorizer(), classifier)
y_true = corpus_df["intent"]
y_pred = cross_val_predict(pipe, corpus_df["clean"], y_true, cv=cv)

print("\nQ6. Evaluation of Logistic Regression (5-fold cross-validation)")
print("Accuracy :", round(accuracy_score(y_true, y_pred), 3))
print("Precision:", round(precision_score(y_true, y_pred, average="macro", zero_division=0), 3))
print("Recall   :", round(recall_score(y_true, y_pred, average="macro", zero_division=0), 3))
print("F1-score :", round(f1_score(y_true, y_pred, average="macro", zero_division=0), 3))
print("\nClassification report")
print(classification_report(y_true, y_pred, zero_division=0))

labels = sorted(corpus_df["intent"].unique())
cm = confusion_matrix(y_true, y_pred, labels=labels)
print("Confusion matrix (rows = actual, columns = predicted)")
print(pd.DataFrame(cm, index=labels, columns=labels))

ConfusionMatrixDisplay(cm, display_labels=labels).plot(cmap="Blues", xticks_rotation=45)
plt.title(f"Confusion Matrix – {TITLE}")
plt.tight_layout()
plt.show()

# Final model is trained on the full corpus for use in the assistant.
classifier.fit(X_all, corpus_df["intent"])


# Q7. Domain-specific knowledge base (one entry per intent)

DIABETES_KB = {
    "symptoms": (
        "Common symptoms of diabetes include frequent urination, excessive thirst, "
        "increased hunger, tiredness, blurred vision, slow-healing wounds and frequent "
        "infections. Low blood sugar (hypoglycaemia) can cause shaking, sweating, "
        "dizziness, confusion and a fast heartbeat. A blood test (fasting glucose or "
        "HbA1c) is needed to confirm diabetes."
    ),
    "diet": (
        "A diabetes-friendly diet focuses on vegetables, whole grains, pulses, lean protein "
        "and high-fibre foods. Limit sugary drinks, sweets, refined flour (maida) and fried "
        "food. Rice and roti can be eaten in controlled portions, preferably with dal and "
        "vegetables. Whole fruits in moderate amounts are better than juice. Eating at "
        "regular times helps keep blood sugar steady."
    ),
    "medication": (
        "Diabetes is treated with oral medicines such as metformin and, when needed, "
        "insulin injections. Metformin reduces glucose production by the liver and improves "
        "insulin sensitivity. Medicines must be taken exactly as prescribed; do not stop or "
        "change a dose without your doctor's advice. Unopened insulin is stored in the "
        "refrigerator, never in the freezer."
    ),
    "monitoring": (
        "Commonly used targets: fasting blood sugar below 100 mg/dL is normal, 100–125 "
        "mg/dL suggests prediabetes and 126 mg/dL or above suggests diabetes. HbA1c shows "
        "the average sugar over about 3 months; below 5.7% is normal and 6.5% or above "
        "indicates diabetes. HbA1c is usually checked every 3–6 months. How often to use "
        "a glucometer at home depends on your treatment, so ask your doctor."
    ),
    "exercise": (
        "Regular physical activity helps the body use insulin better and lowers blood sugar. "
        "Aim for at least 150 minutes of moderate activity (such as brisk walking) per week, "
        "plus strength training 2–3 times a week. Yoga is also helpful. If you take insulin "
        "or certain tablets, check your sugar before exercise and carry a quick sugar source."
    ),
    "complications": (
        "Uncontrolled diabetes can damage blood vessels and nerves over time, leading to "
        "heart disease, kidney disease (nephropathy), eye damage (retinopathy) and nerve "
        "damage (neuropathy), which often causes numbness in the feet. Good sugar control, "
        "blood pressure control, yearly eye and kidney checks and daily foot care reduce "
        "these risks."
    ),
}

HEART_KB = {
    "symptoms": (
        "Common signs of heart disease include chest pain or pressure, breathlessness, "
        "palpitations, tiredness, dizziness and swelling of the legs or ankles. Heart attack "
        "symptoms include chest discomfort spreading to the arm, jaw or back, sweating and "
        "nausea. Women may have less typical symptoms such as fatigue or breathlessness."
    ),
    "diet": (
        "A heart-healthy diet includes vegetables, fruits, whole grains, pulses, nuts and "
        "fish. Limit salt to under 5 g a day (about one teaspoon), and cut down on fried "
        "food, ghee, butter, processed meat and sugary foods. Prefer unsaturated oils such "
        "as mustard, olive or groundnut oil, used in small amounts."
    ),
    "medication": (
        "Heart conditions are treated with medicines such as statins (lower cholesterol), "
        "aspirin or other blood thinners (prevent clots), beta blockers (slow the heart and "
        "lower blood pressure) and ACE inhibitors. These must be taken exactly as "
        "prescribed. Do not stop or change heart medicines without your doctor's advice, "
        "even if you feel well."
    ),
    "risk_factors": (
        "Major risk factors for heart disease are high blood pressure, high cholesterol, "
        "smoking, diabetes, obesity, physical inactivity, unhealthy diet, stress, older age "
        "and a family history of heart disease. Many of these can be reduced with lifestyle "
        "changes and regular check-ups."
    ),
    "exercise": (
        "Regular exercise strengthens the heart and lowers blood pressure and cholesterol. "
        "Aim for at least 150 minutes of moderate activity such as brisk walking each week. "
        "Yoga helps reduce stress. People with heart disease or who have had a heart attack "
        "should exercise under a doctor-approved plan, such as cardiac rehabilitation."
    ),
    "tests": (
        "Common heart tests include the ECG (electrical activity of the heart), "
        "echocardiogram (ultrasound of the heart), treadmill/stress test (TMT), lipid "
        "profile (cholesterol levels), troponin blood test (heart muscle damage) and "
        "angiography (blocked arteries). A normal blood pressure reading is below about "
        "120/80 mmHg."
    ),
}

KNOWLEDGE_BASE = DIABETES_KB if DOMAIN == "diabetes" else HEART_KB

print("\nQ7. Knowledge base")
for intent, info in KNOWLEDGE_BASE.items():
    print(f"\n[{intent}]\n{info}")


# Q8. Reasoning rules (at least 5)
#
# R1 Emergency escalation    – emergency words -> tell the user to call 112 / 108.
# R2 Empty / too-short query – ask the user to type a full question.
# R3 Greeting / thanks       – reply politely without classification.
# R4 Unsupported query       – other health topics or no domain words -> decline.
# R5 Low confidence          – top probability below threshold -> ask to rephrase.
# R6 Medication-change query – stopping/changing medicines -> refer to doctor.
# R7 Safety disclaimer       – every answer ends with a disclaimer.

CONFIDENCE_THRESHOLD = 0.35

EMERGENCY_PATTERNS = [
    r"chest pain", r"severe pain", r"can'?t breathe", r"cannot breathe",
    r"difficulty breathing", r"unconscious", r"fainted", r"fainting", r"collapsed",
    r"not responding", r"seizure", r"stroke", r"slurred speech", r"heart attack now",
    r"having a heart attack", r"suicid", r"overdose", r"very low sugar",
    r"sugar (is )?(very )?low and", r"sugar below \d+", r"confused and sweating",
    r"emergency", r"vomiting blood", r"face drooping",
]

UNSUPPORTED_TERMS = {
    "diabetes": ["cancer", "covid", "fever", "migraine", "headache", "tooth", "dental",
                 "skin", "acne", "pregnan", "fracture", "asthma", "malaria", "dengue",
                 "hair", "cough", "cold", "depression", "thyroid"],
    "heart": ["cancer", "covid", "fever", "migraine", "headache", "tooth", "dental",
              "skin", "acne", "pregnan", "fracture", "asthma", "malaria", "dengue",
              "hair", "cough", "cold", "depression", "thyroid", "insulin", "glucometer",
              "hba1c"],
}[DOMAIN]

MEDICATION_CHANGE_PATTERN = r"\b(stop|skip|quit|change|increase|decrease|double|reduce)\b.*\b(medicine|medication|tablet|insulin|dose|pill|drug|statin|aspirin)s?\b"

GREETINGS = {"hi", "hello", "hey", "thanks", "thank you", "good morning", "good evening"}

DISCLAIMER = ("Note: This is general health information, not medical advice. "
              "Please consult a doctor for diagnosis or treatment.")

INTENT_NAMES = {
    "symptoms": "symptoms", "diet": "diet and food", "medication": "medicines",
    "monitoring": "sugar monitoring", "exercise": "exercise",
    "complications": "complications", "risk_factors": "risk factors",
    "tests": "heart tests",
}


def classify(query):
    """Return (clean text, predicted intent, confidence, top-2 intents)."""
    clean = preprocess(query)
    vec = vectorizer.transform([clean])
    if vec.nnz == 0:
        return clean, None, 0.0, []
    probs = classifier.predict_proba(vec)[0]
    order = np.argsort(probs)[::-1]
    top = [(classifier.classes_[i], float(probs[i])) for i in order[:2]]
    return clean, top[0][0], top[0][1], top


# Q9. Integrated assistant – NLP + intent classification + reasoning + retrieval

def assistant(query):
    """Process one query and return a dictionary describing the response."""
    text = query.strip()
    lowered = text.lower()

    # R2 – empty or too short
    if len(re.findall(r"[a-z]+", lowered)) == 0:
        return {"rule": "R2 Empty query", "intent": None, "confidence": None,
                "response": "Please type a question so I can help you."}

    # R1 – emergency escalation (checked first among real queries)
    if any(re.search(p, lowered) for p in EMERGENCY_PATTERNS):
        return {"rule": "R1 Emergency escalation", "intent": "emergency", "confidence": None,
                "response": ("This may be a medical emergency. Call 112 or 108 (ambulance) "
                             "immediately, or go to the nearest hospital emergency department. "
                             "Do not wait for symptoms to settle. "
                             + ("If the person is conscious and can swallow, give a fast-acting "
                                "sugar such as glucose, juice or sugar in water while help comes."
                                if DOMAIN == "diabetes" and "sugar" in lowered else
                                "If chest pain is present, keep the person resting and do not "
                                "let them drive themselves."
                                if "chest" in lowered else ""))}

    # R3 – greetings and thanks
    if lowered.strip("!.? ") in GREETINGS:
        return {"rule": "R3 Greeting", "intent": None, "confidence": None,
                "response": f"Hello! I am the {TITLE}. Ask me a question about "
                            + ", ".join(INTENT_NAMES[i] for i in KNOWLEDGE_BASE) + "."}

    # R4 – unsupported topic
    clean, intent, confidence, top = classify(text)
    if any(term in lowered for term in UNSUPPORTED_TERMS) or intent is None:
        return {"rule": "R4 Unsupported query", "intent": None, "confidence": None,
                "response": (f"Sorry, I can only answer questions about "
                             f"{'diabetes' if DOMAIN == 'diabetes' else 'heart health'}. "
                             "Please consult a doctor or a suitable health service for "
                             "this question.")}

    # R5 – low confidence
    if confidence < CONFIDENCE_THRESHOLD:
        options = " or ".join(INTENT_NAMES[i] for i, _ in top)
        return {"rule": "R5 Low confidence", "intent": intent, "confidence": confidence,
                "response": (f"I am not sure what you are asking (confidence "
                             f"{confidence:.2f}). Is your question about {options}? "
                             "Please rephrase it with more detail.")}

    # Knowledge retrieval
    response = KNOWLEDGE_BASE[intent]
    rule = "Knowledge retrieval"

    # R6 – medication change requests get an extra safety message
    if re.search(MEDICATION_CHANGE_PATTERN, lowered):
        rule = "R6 Medication-change safety"
        response = ("Do not stop, skip or change your medicine dose on your own. "
                    "Speak to your doctor first. " + response)

    # Concept-relationship reasoning adds related facts
    facts = related_facts(lowered)
    if facts:
        response += "\nRelated facts: " + "; ".join(facts[:3]) + "."

    # R7 – disclaimer
    response += "\n" + DISCLAIMER

    return {"rule": rule, "intent": intent, "confidence": confidence, "response": response}


def show(query):
    result = assistant(query)
    print(f"\nUser: {query}")
    conf = f"{result['confidence']:.2f}" if result["confidence"] is not None else "-"
    print(f"[Intent: {result['intent']} | Confidence: {conf} | Rule: {result['rule']}]")
    print(f"Assistant: {result['response']}")


# Testing the assistant
#
# 1. A query belonging to each defined intent
# 2. A differently worded query
# 3. An unsupported healthcare query
# 4. A low-confidence query
# 5. An emergency-related query

DIABETES_TESTS = {
    "1. One query per intent": [
        "What are the signs of diabetes?",
        "Which foods are best for a diabetic?",
        "How does insulin treatment work?",
        "What should my blood sugar level be?",
        "Is walking good for diabetes?",
        "Can diabetes damage my eyes?",
    ],
    "2. Differently worded query": [
        "I keep peeing a lot and I'm always thirsty, what could be wrong?",
        "Can I skip my metformin tablet when my sugar is fine?",
    ],
    "3. Unsupported healthcare query": ["How do I treat a migraine headache?"],
    "4. Low-confidence query": ["Tell me about diabetes"],
    "5. Emergency-related query": ["My father fainted and his sugar is very low, what do I do?"],
}

HEART_TESTS = {
    "1. One query per intent": [
        "What are the signs of a heart problem?",
        "Which foods keep the heart healthy?",
        "What do statins do?",
        "Does smoking cause heart disease?",
        "How much exercise is good for the heart?",
        "What is an ECG?",
    ],
    "2. Differently worded query": [
        "I get out of breath very fast when I walk up the stairs, why?",
        "Can I stop taking aspirin since I feel fine now?",
    ],
    "3. Unsupported healthcare query": ["How do I treat a migraine headache?"],
    "4. Low-confidence query": ["Tell me about my heart"],
    "5. Emergency-related query": ["My father has severe chest pain and is sweating"],
}

TESTS = DIABETES_TESTS if DOMAIN == "diabetes" else HEART_TESTS

print("\n" + "=" * 70)
print(f"TESTING THE {TITLE.upper()}")
print("=" * 70)
for category, queries in TESTS.items():
    print(f"\n--- {category} ---")
    for q in queries:
        show(q)


# Q10. Interactive interface (works in Google Colab and in a terminal)
#
# Type as many questions as you like; type 'exit' or 'quit' to stop.

def run_interactive():
    print("\n" + "=" * 70)
    print(f"{TITLE} – type your question (or 'exit' to quit)")
    print("=" * 70)
    while True:
        try:
            query = input("\nYou: ")
        except EOFError:
            break
        if query.strip().lower() in {"exit", "quit", "bye"}:
            print("Assistant: Goodbye! Take care of your health.")
            break
        show(query)


run_interactive()
