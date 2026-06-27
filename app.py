from flask import Flask, render_template, request, send_file
import pandas as pd
import pickle
import os
from werkzeug.utils import secure_filename
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# -----------------------------
# Upload Folder
# -----------------------------
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# -----------------------------
# Load Saved AI Files
# -----------------------------
with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

with open("tfidf_matrix.pkl", "rb") as f:
    tfidf_matrix = pickle.load(f)

with open("resume_data.pkl", "rb") as f:
    df_resume = pickle.load(f)

# -----------------------------
# Global Variable
# -----------------------------
latest_result = None


# -----------------------------
# Home Page
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------
# Predict Route
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():

    global latest_result

    job_description = request.form["job_description"]

    # -----------------------------
    # Resume Upload
    # -----------------------------
    uploaded_resume = request.files.get("resume")

    uploaded_filename = ""

    if uploaded_resume and uploaded_resume.filename != "":

        uploaded_filename = secure_filename(
            uploaded_resume.filename
        )

        uploaded_resume.save(
            os.path.join(
                app.config["UPLOAD_FOLDER"],
                uploaded_filename
            )
        )

    # -----------------------------
    # TF-IDF
    # -----------------------------
    job_vector = tfidf.transform([job_description])

    # -----------------------------
    # Cosine Similarity
    # -----------------------------
    similarity_scores = cosine_similarity(
        job_vector,
        tfidf_matrix
    )

    scores = similarity_scores.flatten() * 100

    ranking_df = pd.DataFrame({
        "Resume_ID": range(len(scores)),
        "Match_Score": scores
    })

    # -----------------------------
    # Match Status
    # -----------------------------
    def get_status(score):

        if score >= 40:
            return "Excellent"

        elif score >= 30:
            return "Good"

        elif score >= 20:
            return "Average"

        else:
            return "Poor"

    ranking_df["Status"] = ranking_df["Match_Score"].apply(
        get_status
    )

    ranking_df = ranking_df.sort_values(
        by="Match_Score",
        ascending=False
    )

    top10 = ranking_df.head(10).copy()

    latest_result = top10

    highest_score = round(
        top10.iloc[0]["Match_Score"],
        2
    )

    average_score = round(
        top10["Match_Score"].mean(),
        2
    )

    total_resumes = len(df_resume)

    return render_template(
        "index.html",
        job_description=job_description,
        uploaded_filename=uploaded_filename,
        results=top10.to_dict(orient="records"),
        highest_score=highest_score,
        average_score=average_score,
        total_resumes=total_resumes
    )


# -----------------------------
# Download CSV
# -----------------------------
@app.route("/download")
def download():

    global latest_result
    if latest_result is not None:

        latest_result.to_csv(
            "Top10_Resume_Result.csv",
            index=False
        )

        return send_file(
            "Top10_Resume_Result.csv",
            as_attachment=True
        )

    return "No Results Available"


# -----------------------------
# Run Flask
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)