
import streamlit as st
import pandas as pd
import joblib


# Prediction History
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Load model, scaler and dataset
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")
df = pd.read_csv("data/creditcard.csv")

st.title("💳 Credit Card Fraud Detection System")
st.write("AI-Based Transaction Risk Analysis")
st.divider()

# Dashboard metrics
total = len(df)
fraud = int(df["Class"].sum())
normal = total - fraud

col1, col2, col3 = st.columns(3)
col1.metric("Total Transactions", f"{total:,}")
col2.metric("Normal Transactions", f"{normal:,}")
col3.metric("Fraud Transactions", f"{fraud:,}")

st.divider()

# Analyze existing dataset transaction
st.subheader("🔍 Analyze a Dataset Transaction")

index = st.number_input(
    "Enter transaction row number",
    min_value=0,
    max_value=len(df) - 1,
    value=0,
    step=1
)

if st.button("Analyze Transaction", type="primary"):
    transaction = df.iloc[[int(index)]]
    actual_class = int(transaction["Class"].iloc[0])

    X = transaction.drop("Class", axis=1)
    X_scaled = scaler.transform(X)

    prediction = int(model.predict(X_scaled)[0])
    probability = model.predict_proba(X_scaled)[0][1]

    
    
    



    st.subheader("📊 Analysis Result")
    st.metric("Model Fraud Risk Score", f"{probability:.2%}")

    if prediction == 1:
        st.error("⚠️ Model classified this transaction as Potential Fraud")
    else:
        st.success("✅ Model classified this transaction as Normal")

    st.write(
        "Actual dataset label:",
        "Fraud" if actual_class == 1 else "Normal"
    )

st.divider()

# NEW FEATURE: Upload CSV and analyze multiple transactions
st.subheader("📁 Upload Your Own Transaction CSV")

st.write(
    "Upload a CSV containing the same input columns used to train "
    "the model. The Class column is optional."
)

uploaded_file = st.file_uploader(
    "Choose a transaction CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        uploaded_df = pd.read_csv(uploaded_file)

        # Use the exact feature names expected by the model
        feature_columns = list(scaler.feature_names_in_)

        missing_columns = [
            col for col in feature_columns
            if col not in uploaded_df.columns
        ]

        if missing_columns:
            st.error(
                "CSV is missing required columns: "
                + ", ".join(missing_columns)
            )
        elif uploaded_df.empty:
            st.warning("The uploaded CSV is empty.")
        else:
            X_upload = uploaded_df[feature_columns]

            if X_upload.isnull().any().any():
                st.error("CSV contains missing values. Please fix them first.")
            elif not all(
                pd.api.types.is_numeric_dtype(X_upload[col])
                for col in feature_columns
            ):
                st.error("All model input columns must contain numeric values.")
            else:
                X_scaled = scaler.transform(X_upload)
                predictions = model.predict(X_scaled)
                probabilities = model.predict_proba(X_scaled)[:, 1]

                results = uploaded_df.copy()
                results["Predicted_Fraud"] = predictions
                results["Fraud_Risk_Score"] = probabilities
                results["Predicted_Status"] = results[
                    "Predicted_Fraud"
                ].map({
                    0: "Normal",
                    1: "Potential Fraud"
                })

                fraud_count = int((predictions == 1).sum())
                normal_count = len(predictions) - fraud_count

                col1, col2, col3 = st.columns(3)
                col1.metric("Uploaded Transactions", f"{len(results):,}")
                col2.metric("Potential Fraud", f"{fraud_count:,}")
                col3.metric("Predicted Normal", f"{normal_count:,}")

                st.subheader("📋 Prediction Results")
                st.dataframe(results, use_container_width=True)

                csv_data = results.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "⬇️ Download Prediction Report",
                    data=csv_data,
                    file_name="fraud_detection_report.csv",
                    mime="text/csv"
                )

    except Exception as e:
        st.error(f"Could not process this CSV: {e}")

st.divider()

# Transaction distribution chart
st.subheader("📊 Dataset Transaction Distribution")

chart_data = pd.DataFrame({
    "Transaction Type": ["Normal", "Fraud"],
    "Count": [normal, fraud]
})

st.bar_chart(chart_data.set_index("Transaction Type"))

st.divider()
st.caption(
    "Educational project using a public dataset. "
    "Predictions are model estimates, not confirmed fraud. "
    "This demonstration is not a real payment security system."
)

# ==========================================
# ADVANCED FEATURE: MODEL COMPARISON LAB
# ==========================================

st.divider()
st.title("🧪 Model Comparison Lab")
st.write(
    "Compare three machine learning algorithms "
    "on the same unseen test dataset."
)

@st.cache_data(show_spinner=False)
def compare_models(data):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        confusion_matrix
    )

    X = data.drop("Class", axis=1)
    y = data["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler_comparison = StandardScaler()
    X_train_scaled = scaler_comparison.fit_transform(X_train)
    X_test_scaled = scaler_comparison.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
    }

    summary = []
    matrices = {}

    for name, model_item in models.items():
        model_item.fit(X_train_scaled, y_train)

        predictions = model_item.predict(X_test_scaled)
        probabilities = model_item.predict_proba(X_test_scaled)[:, 1]

        summary.append({
            "Model": name,
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1-Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(
                y_test, probabilities
            )
        })

        matrices[name] = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist()

    return pd.DataFrame(summary), matrices


if st.button("🚀 Run Model Comparison", type="primary"):
    with st.spinner(
        "Training and evaluating models... This may take a few minutes."
    ):
        comparison_results, confusion_matrices = compare_models(df)

    st.success("Model comparison completed!")

    st.subheader("📊 Performance Comparison")
    st.caption(
        "All models use the same stratified 80/20 train-test split."
    )

    st.dataframe(
        comparison_results.style.format({
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-Score": "{:.4f}",
            "ROC-AUC": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("📈 Compare Model Metrics")

    chart_metric = st.selectbox(
        "Choose a metric",
        ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    )

    st.bar_chart(
        comparison_results.set_index("Model")[[chart_metric]]
    )

    st.subheader("🔎 Confusion Matrix")

    selected_model = st.selectbox(
        "Select a model",
        list(confusion_matrices.keys())
    )

    cm = confusion_matrices[selected_model]

    st.write(
        "Rows = Actual class | Columns = Predicted class"
    )
    st.write("Class 0 = Normal | Class 1 = Fraud")

    st.dataframe(
        pd.DataFrame(
            cm,
            index=["Actual Normal", "Actual Fraud"],
            columns=["Predicted Normal", "Predicted Fraud"]
        ),
        use_container_width=True
    )

    st.info(
        "Compare fraud Recall with Precision and F1-Score. "
        "A model that catches more fraud may also flag more "
        "normal transactions incorrectly."
    )

# ==========================================
# EXPLAINABLE AI (XAI)
# ==========================================

st.divider()
st.title("🧠 Explainable AI")
st.write(
    "Understand which input features contribute to "
    "the model's fraud prediction."
)

@st.cache_resource
def load_shap_explainer():
    import shap

    # Explain the existing trained Logistic Regression model
    return shap.LinearExplainer(model, scaler.transform(
        df.drop("Class", axis=1).iloc[:1000]
    ))

try:
    import shap
    import matplotlib.pyplot as plt

    st.subheader("🔍 Explain a Dataset Transaction")

    xai_index = st.number_input(
        "Select row number for explanation",
        min_value=0,
        max_value=len(df) - 1,
        value=0,
        step=1,
        key="xai_transaction_index"
    )

    if st.button("Explain This Transaction"):
        with st.spinner("Generating explanation..."):
            feature_names = list(df.drop("Class", axis=1).columns)

            transaction = df.drop("Class", axis=1).iloc[
                [int(xai_index)]
            ]
            scaled_transaction = scaler.transform(transaction)

            # SHAP LinearExplainer for Logistic Regression
            background = scaler.transform(
                df.drop("Class", axis=1).sample(
                    n=min(200, len(df)),
                    random_state=42
                )
            )

            explainer = shap.LinearExplainer(
                model, background
            )
            shap_values = explainer(scaled_transaction)

            st.subheader("Feature Contribution")

            explanation_df = pd.DataFrame({
                "Feature": feature_names,
                "SHAP Value": shap_values.values[0]
            })

            explanation_df["Absolute Impact"] = (
                explanation_df["SHAP Value"].abs()
            )

            explanation_df = explanation_df.sort_values(
                "Absolute Impact", ascending=False
            ).head(10)

            st.caption(
                "Positive SHAP values push the model toward fraud; "
                "negative values push it toward normal. "
                "These are model contributions, not proof of cause."
            )

            st.bar_chart(
                explanation_df.set_index("Feature")[["SHAP Value"]]
            )

            st.subheader("Top Contributing Features")
            st.dataframe(
                explanation_df[
                    ["Feature", "SHAP Value"]
                ].style.format({"SHAP Value": "{:.5f}"}),
                use_container_width=True,
                hide_index=True
            )

except Exception as e:
    st.error(f"Explainable AI could not load: {e}")
    st.info(
        "Check that SHAP is installed in the project's virtual environment."
    )


# ==========================================
# MODEL EVALUATION DASHBOARD
# ==========================================

st.divider()
st.title("📈 Model Evaluation Dashboard")

st.write(
    "Evaluate how well the trained model identifies "
    "fraudulent transactions."
)

if st.button("📊 Show Model Evaluation"):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        confusion_matrix,
        accuracy_score
    )

    with st.spinner("Evaluating model..."):
        X = df.drop("Class", axis=1)
        y = df["Class"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        X_test_scaled = scaler.transform(X_test)
        predictions = model.predict(X_test_scaled)
        probabilities = model.predict_proba(X_test_scaled)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )
        roc_auc = roc_auc_score(y_test, probabilities)

        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", f"{accuracy:.2%}")
        col2.metric("Precision", f"{precision:.2%}")
        col3.metric("Fraud Recall", f"{recall:.2%}")

        col4, col5 = st.columns(2)
        col4.metric("F1-Score", f"{f1:.4f}")
        col5.metric("ROC-AUC", f"{roc_auc:.4f}")

        st.subheader("🔎 Confusion Matrix")

        cm = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        )

        cm_df = pd.DataFrame(
            cm,
            index=["Actual Normal", "Actual Fraud"],
            columns=["Predicted Normal", "Predicted Fraud"]
        )

        st.dataframe(
            cm_df,
            use_container_width=True
        )

        tn, fp, fn, tp = cm.ravel()

        st.write(f"✅ Correctly identified normal: {tn:,}")
        st.write(f"⚠️ Normal transactions flagged as fraud: {fp:,}")
        st.write(f"❌ Fraud transactions missed: {fn:,}")
        st.write(f"🎯 Fraud transactions detected: {tp:,}")

        st.info(
            "Accuracy alone can be misleading for imbalanced datasets. "
            "Check fraud Recall, Precision and F1-Score together."
        )

