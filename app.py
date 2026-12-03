from pathlib import Path
import random

import pandas as pd
import streamlit as st

from inference import JobGuard

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Fake Job Advertisement Detection", page_icon="🛡️", layout="centered")
st.markdown("""
<style>
    [data-testid="stTextArea"] {
        height: auto !important;
    }
    [data-testid="stTextArea"] [data-testid="stTextAreaRootElement"] {
        flex-shrink: 0 !important;
    }
    [data-testid="stTextArea"] [data-testid="InputInstructions"] {
        position: static !important;
        margin-top: 6px !important;
        padding-right: 4px !important;
        text-align: right !important;
        flex-shrink: 0 !important;
        white-space: normal !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    return JobGuard()


EXAMPLES = [
    ("Legitimate-looking", "Software Developer", "We are hiring a software developer to maintain web applications, review code, and collaborate with our engineering team. Applicants should have experience with Python, SQL, and version control."),
    ("Legitimate-looking", "Dental Clinic Receptionist", "An established dental clinic is seeking a full-time receptionist to manage appointments, patient records and telephone enquiries. Previous administrative experience is preferred. The successful candidate will receive training in our scheduling system."),
    ("Legitimate-looking", "Junior Financial Analyst", "Prepare monthly financial reports, analyze expenditure and support budgeting activities. A degree in finance or economics and strong Excel skills are preferred. Applicants will complete an interview and a short analytical exercise."),
    ("Legitimate-looking", "Warehouse Inventory Coordinator", "Coordinate incoming deliveries, maintain inventory records and investigate stock discrepancies. This is a full-time on-site position with scheduled shifts. Experience with inventory management software is desirable."),
    ("Legitimate-looking", "Primary School Teaching Assistant", "Support classroom activities, prepare learning materials and help pupils with their daily tasks under the supervision of a qualified teacher. Relevant experience and standard safeguarding checks are required."),
    ("Suspicious", "Remote Data Entry Assistant", "Work from home and earn $5,000 per month with no experience. Immediate start. Send a registration fee before beginning work. Contact the recruiter directly for payment instructions."),
    ("Suspicious", "Online Payment Processing Assistant", "Earn $800 per week processing payments from home. No interview is required. Applicants are asked to use their personal bank accounts to receive company payments."),
    ("Suspicious", "Mystery Shopper", "Receive advance payments for shopping assignments. You will be asked to deposit a cheque and return the unused portion of the funds. No prior experience is necessary."),
    ("Suspicious", "International Travel Assistant", "Immediate hiring with guaranteed high earnings. Candidates must pay an advance processing fee for travel documents before receiving a contract. No formal interview is required."),
    ("Suspicious", "Home-Based Package Inspector", "Earn money from home by receiving and forwarding packages. Applicants are offered unusually high weekly pay without an interview and are asked to provide sensitive personal information before a contract is issued."),
    ("Ambiguous", "Remote Marketing Assistant", "We are looking for motivated individuals to join our growing international company. Flexible working hours, competitive earnings and full training provided. No previous experience is required. Apply today to learn more about the opportunity."),
    ("Ambiguous", "International Sales Representative", "Join a growing sales team with flexible working hours, uncapped commission and training provided. Responsibilities include contacting prospective customers and introducing our products. Further details are available during recruitment."),
    ("Ambiguous", "Freelance Content Writer", "We are seeking freelance writers to create short articles for online clients. Hours are flexible and payment depends on the number of completed assignments. Submit a writing sample to be considered."),
    ("Ambiguous", "Event Support Assistant", "We need energetic individuals for temporary event assignments. Shifts vary and training is provided. Competitive rates are available depending on experience and availability. Contact the recruitment team for details."),
    ("Ambiguous", "Customer Support Associate", "A growing online business seeks customer support associates for remote shifts. Training is provided and applicants should have strong communication skills. The exact schedule and compensation will be discussed during the interview."),
]


def load_example(index=None):
    if index is None:
        index = st.session_state["example_choice"]
    _, title, description = EXAMPLES[index]
    st.session_state["job_title"] = title
    st.session_state["job_description"] = description
    st.session_state["example_choice"] = index
    st.session_state["last_example"] = index


def random_example():
    previous = st.session_state.get("last_example")
    choices = [i for i in range(len(EXAMPLES)) if i != previous]
    load_example(random.choice(choices))


def clear_screening():
    st.session_state["job_title"] = ""
    st.session_state["job_description"] = ""


st.title("Fake Job Advertisement Detection")
st.markdown("**Machine Learning-Based Fraud Screening**")
st.caption("TF-IDF · Logistic regression · MLP")

model = load_models()
config = model.config
screen, evaluation = st.tabs(["Screen an advertisement", "Model performance"])

with screen:
    st.write("Enter an English-language job advertisement. Both trained models will assess the same text independently.")
    with st.expander("Try an example", expanded=True):
        st.write("Choose one of 15 fictional advertisements or load a random example directly into the screening fields. These examples are for demonstration, not part of the evaluation dataset.")
        selected = st.selectbox(
            "Choose an example",
            options=list(range(len(EXAMPLES))),
            format_func=lambda i: EXAMPLES[i][1],
            key="example_choice"
        )
        with st.container():
            st.caption(EXAMPLES[selected][2])
        load_column, random_column = st.columns(2)
        with load_column:
            st.button("Load example", on_click=load_example, use_container_width=True)
        with random_column:
            st.button("Random example", on_click=random_example, use_container_width=True)
        st.caption("Fictional examples do not have verified labels or guaranteed model predictions.")

    with st.form("screening_form"):
        title = st.text_input("Job title", placeholder="e.g. Marketing Assistant", max_chars=500, key="job_title")
        description = st.text_area("Job description", placeholder="Paste the advertisement here...", height=240, max_chars=50000, key="job_description")
        analyze_column, clear_column = st.columns([3, 1])
        with analyze_column:
            submitted = st.form_submit_button("Analyze advertisement", type="primary", use_container_width=True)
        with clear_column:
            st.form_submit_button("Clear", on_click=clear_screening, use_container_width=True)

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
                    st.warning("The models disagree: one flagged this advertisement and the other did not. Independently verify the employer before proceeding.")
                if len(description.split()) < 20:
                    st.caption("Short input: the models have limited text to assess.")
                st.caption(f"Recognized word and phrase features: {prediction['recognized_features']:,}")
                st.write("Scores are uncalibrated model outputs, not probabilities of fraud. Each model uses its own validation-selected threshold.")

    st.divider()
    st.markdown("[View project source code on GitHub](https://github.com/electronicx323/Fake-Job-Ad-Detection)")
    st.caption("Research prototype trained on historical advertisements. It does not check company identity, website authenticity or current scam reports. Never rely on this result alone, independently verify employers and avoid sharing money or sensitive information with unverified recruiters.")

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