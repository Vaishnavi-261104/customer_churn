
import pandas as pd
import joblib
import streamlit as st

# Load Trained Model
classifier = joblib.load("churn_model.pkl")


def welcome():
    return "Welcome to Customer Churn Prediction"


# Prediction Function
def predict_customer_churn(
    credit_score,
    country,
    gender,
    age,
    tenure,
    balance,
    products_number,
    credit_card,
    active_member,
    estimated_salary
):

    # Convert categorical values
    country_mapping = {
        "France": 0,
        "Germany": 1,
        "Spain": 2
    }

    gender_mapping = {
        "Female": 0,
        "Male": 1
    }

    # Create Input DataFrame
    input_data = pd.DataFrame([{
        "credit_score": credit_score,
        "country": country_mapping[country],
        "gender": gender_mapping[gender],
        "age": age,
        "tenure": tenure,
        "balance": balance,
        "products_number": products_number,
        "credit_card": credit_card,
        "active_member": active_member,
        "estimated_salary": estimated_salary
    }])

    prediction = classifier.predict(input_data)

    return prediction[0]


# Main Function
def main():

    st.set_page_config(
        page_title="Customer Churn Prediction",
        page_icon="🏦",
        layout="centered"
    )

    # Custom CSS
    st.markdown("""
    <style>

    .stApp {
        background: linear-gradient(
            135deg,
            #c9d6e4,
            #aebfd1,
            #d7e1eb
        );
    }

    h1 {
        color: #173b70 !important;
        font-weight: 800 !important;
        text-align: center;
    }

    .header-box {
        background-color: #173b70;
        padding: 15px;
        border-radius: 15px;
        border: 2px solid #0f2d55;
        box-shadow: 0px 8px 18px rgba(0,0,0,0.30);
        margin-bottom: 25px;
    }

    .header-text {
        color: white;
        font-weight: 600;
    }

    </style>
    """, unsafe_allow_html=True)

    # Application Title
    st.title("🏦 Customer Churn Prediction")

    st.subheader("🔍 Predict Customer Churn")

    st.write("Enter Customer Details Below")

    # Customer Information

    credit_score = st.number_input(
        "📊 Credit Score",
        min_value=300,
        max_value=900,
        value=650
    )

    country = st.selectbox(
        "🌍 Country",
        ["France", "Germany", "Spain"]
    )

    gender = st.selectbox(
        "👤 Gender",
        ["Female", "Male"]
    )

    age = st.number_input(
        "🎂 Age",
        min_value=18,
        max_value=100,
        value=35
    )

    tenure = st.number_input(
        "📅 Tenure",
        min_value=0,
        max_value=10,
        value=5
    )

    balance = st.number_input(
        "💰 Account Balance",
        min_value=0.0,
        value=50000.0
    )

    products_number = st.selectbox(
        "🏦 Number of Products",
        [1, 2, 3, 4]
    )

    credit_card = st.selectbox(
        "💳 Credit Card",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    active_member = st.selectbox(
        "👥 Active Member",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    estimated_salary = st.number_input(
        "💵 Estimated Salary",
        min_value=0.0,
        value=50000.0
    )

    # Prediction Button
    if st.button("🔍 Predict Customer Churn"):

        result = predict_customer_churn(
            credit_score,
            country,
            gender,
            age,
            tenure,
            balance,
            products_number,
            credit_card,
            active_member,
            estimated_salary
        )

        if result == 1:

            st.error(
                "⚠️ Customer is likely to leave the bank!"
            )

        else:

            st.success(
                "✅ Customer is likely to stay with the bank!"
            )

    # About Button
    if st.button("ℹ️ About"):

        st.markdown("""
        📚 **Let's Learn**

        🚀 Built with Streamlit

        🤖 Machine Learning Based Customer Churn Prediction

        🏦 Random Forest Classifier
        """)


if __name__ == "__main__":
    main()
