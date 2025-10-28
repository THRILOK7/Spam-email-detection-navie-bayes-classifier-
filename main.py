# Import required libraries
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Sample dataset
emails = [
    "Win a free iPhone now",
    "Claim your free prize money",
    "Lowest price guaranteed, buy now",
    "Meeting at office tomorrow",
    "Project submission deadline extended",
    "Let’s have lunch today",
]

labels = ["spam", "spam", "spam", "ham", "ham", "ham"]

# Step 1: Convert text into numerical features
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

# Step 2: Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.33, random_state=42)

# Step 3: Train the Naïve Bayes Classifier
model = MultinomialNB()
model.fit(X_train, y_train)

# Step 4: Predict on test data
y_pred = model.predict(X_test)

# Step 5: Evaluate the model
print("Predictions:", y_pred)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 6: Test with a new email
new_email = ["Win a cash prize now"]
new_data = vectorizer.transform(new_email)
prediction = model.predict(new_data)
print("\nNew Email Prediction:", prediction[0])
