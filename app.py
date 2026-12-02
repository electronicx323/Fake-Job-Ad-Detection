from pathlib import Path

import pandas as pd
import streamlit as st

from inference import JobGuard

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Fake Job Advertisement Detection", page_icon="🛡️", layout="centered")


@st.cache_resource
def load_models():
    return JobGuard()


st.title("Fake Job Advertisement Detection")
st.markdown("**Machine Learning-Based Fraud Screening**")
st.caption("University machine learning project · TF-IDF · Logistic regression · MLP")

model = load_models()
config = model.config
screen, evaluation = st.tabs(["Screen an advertisement", "Model performance"])

with screen:
    st.write("Enter an English-language job advertisement. Both trained models will assess the same text independently.")
    with st.form("screening_form"):
        title = st.text_input("Job title", placeholder="e.g. Marketing Assistant", max_chars=500)
        description = st.text_area("Job description", placeholder="Paste the advertisement here...", height=240, max_chars=50000)
        submitted = st.form_submit_button("Analyze advertisement", type="primary", use_container_width=True)

    if submitted:
        if not description.strip():
            st.warning("Please enter a job description before analyzing.")
        else:
            try:
                prediction = model.predict(title, description)
            except ValueError as exc:
                st.warning(str(exc))
            else:
                if prediction["mlp_flag"]:
                    st.warning("MLP result: potentially fraudulent — flagged for review")
                else:
                    st.info("MLP result: not flagged — legitimacy has not been verified")
                left, right = st.columns(2)
                for column, name, key, threshold in [
                    (left, "MLP neural network", "mlp", config["mlp_threshold"]),
                    (right, "Logistic regression", "baseline", config["baseline_threshold"])
                ]:
                    with column:
                        st.markdown(f"**{name}**")
                        score = prediction[f"{key}_score"]
                        st.metric("Fraud score (0–1)", f"{score:.4f}")
                        st.progress(score)
                        st.caption(f"Flagging threshold: {threshold:.4f}")
                        st.write("Flagged" if prediction[f"{key}_flag"] else "Not flagged")
                if prediction["mlp_flag"] != prediction["baseline_flag"]:
                    st.warning("The models disagree. Manual review is especially important.")
                if len(description.split()) < 20:
                    st.caption("Short input: the models have limited text to assess.")
                st.caption(f"Recognized word and phrase features: {prediction['recognized_features']:,}")
                st.write("Scores are uncalibrated model outputs, not probabilities of fraud. Each model uses its own validation-selected threshold.")

    with st.expander("Example inputs for the live demonstration"):
        st.write("These fictional examples are not part of the evaluation dataset. Try them or enter your own text.")
        st.markdown("**Example A — Software Developer**")
        st.code("We are hiring a software developer to maintain web applications, review code, and collaborate with our engineering team. Applicants should have experience with Python, SQL, and version control.", language=None)
        st.markdown("**Example B — Remote Data Entry Assistant**")
        st.code("Work from home and earn $5,000 per month with no experience. Immediate start. Send a registration fee before beginning work. Contact the recruiter directly for payment instructions.", language=None)
        st.caption("Example wording is illustrative; the models may classify either example incorrectly.")

    st.divider()
    st.caption("Research prototype trained on historical advertisements. It does not check company identity, website authenticity or current scam reports. Never rely on this result alone; independently verify employers and avoid sharing money or sensitive information with unverified recruiters.")

with evaluation:
    st.subheader("Held-out test results")
    st.write("Both models were evaluated on the same 2,338 advertisements, including 100 labelled fraudulent advertisements. Thresholds were selected on the validation set, not the test set.")
    results = pd.read_csv(ROOT / "results" / "model_comparison.csv", index_col=0)
    display_results = results[["Logistic Regression", "MLP"]] * 100
    st.dataframe(display_results.style.format("{:.2f}%"), use_container_width=True)
    st.bar_chart(display_results.loc[["Precision", "Recall", "F1-score", "Average Precision"]], y_label="Score (%)", stack=False)
    counts = pd.read_csv(ROOT / "results" / "detection_summary.csv", index_col=0)
    st.dataframe(counts, use_container_width=True)
    st.write("The MLP reduced false alarms from 34 to 16 and improved fraud-class F1-score, but missed 45 of 100 fraudulent advertisements at its selected threshold. It is not a substitute for manual review.")
    with st.expander("Training methodology"):
        st.write("17,880 original advertisements; 15,584 after text deduplication. Stratified 70/15/15 split. TF-IDF fitted only on training data with 10,000 word and phrase features. Both models used class weighting. The MLP was trained in PyTorch with two hidden layers (128 and 32 neurons), ReLU, dropout, Adam and early stopping. The best validation epoch was 11. The app uses the same learned weights with equivalent NumPy inference on CPU.")
