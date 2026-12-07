import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import datetime
import random

# ---------------- BASIC PAGE SETUP ----------------
st.set_page_config(
    page_title="AI Diabetic Retinopathy Assistant",
    page_icon="👁️",
    layout="wide"
)

# ---------------- CUSTOM STYLING ----------------
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top left, #e0f2fe 0, #f9fafb 45%, #eef2ff 100%);
    }
    .big-title {
        font-size: 2.4rem;
        font-weight: 800;
        padding: 0.3rem 0 0.8rem 0;
        background: -webkit-linear-gradient(45deg, #2563eb, #0891b2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
    }
    .subtitle {
        font-size: 0.95rem;
        color: #4b5563;
        text-align: center;
    }
    .glass-card {
        padding: 1rem 1.2rem;
        border-radius: 18px;
        border: 1px solid rgba(148, 163, 184, 0.4);
        background: rgba(255, 255, 255, 0.9);
        box-shadow: 0 18px 35px rgba(15, 23, 42, 0.08);
        margin-bottom: 1rem;
    }
    .metric-card {
        padding: 0.7rem 1rem;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.6);
        background: rgba(248, 250, 252, 0.9);
        margin-bottom: 0.7rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --------------- LOAD MODEL -----------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/dr_model.keras")

MODEL = load_model()

CLASS_NAMES = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR"
]

# --------------- RECOMMENDATIONS ------------------
RECOMMENDATIONS = {
    "No DR": {
        "advice": [
            "Maintain stable blood sugar levels",
            "Annual retina screening",
            "Eat antioxidant-rich foods"
        ],
        "products": [
            "Blue light blocking glasses",
            "Lutein + Zeaxanthin supplements",
            "Artificial tear drops"
        ]
    },
    "Mild DR": {
        "advice": [
            "Check glucose daily",
            "Reduce mobile & screen eye strain",
            "6-month eye checkups"
        ],
        "products": [
            "Glucometer",
            "Omega-3 supplements",
            "Lubricant eye drops"
        ]
    },
    "Moderate DR": {
        "advice": [
            "Consult ophthalmologist",
            "Follow diabetic nutrition plan",
            "Improve HbA1c levels"
        ],
        "products": [
            "Blood pressure monitor",
            "Sugar-free nutrition powder",
            "Preservative-free eye drops"
        ]
    },
    "Severe DR": {
        "advice": [
            "Immediate retina specialist visit",
            "Possibility of laser therapy"
        ],
        "products": [
            "Retina health supplements",
            "Diabetic monitoring kit",
            "UV protection glasses"
        ]
    },
    "Proliferative DR": {
        "advice": [
            "URGENT retina clinic consultation",
            "Anti-VEGF or surgical treatment likely"
        ],
        "products": [
            "Medical retina supplements",
            "Continuous glucose monitor",
            "Smart BP meter"
        ]
    }
}

# --------------- STAGE INFO ------------------
STAGE_INFO = {
    "No DR": {
        "score": 0,
        "description": "No visible signs of diabetic retinopathy. Continue regular checkups."
    },
    "Mild DR": {
        "score": 1,
        "description": "Early signs present. Lifestyle control and regular eye monitoring are important."
    },
    "Moderate DR": {
        "score": 2,
        "description": "Damage is progressing. You should consult an ophthalmologist soon."
    },
    "Severe DR": {
        "score": 3,
        "description": "Advanced damage. Immediate retina specialist visit is recommended."
    },
    "Proliferative DR": {
        "score": 4,
        "description": "Vision-threatening stage. URGENT retina clinic consultation is needed."
    }
}

# ---------------- DEMO HOSPITAL / DOCTOR DATA ----------------
HOSPITAL_DATA = {
    "Hyderabad": [
        {
            "name": "City Retina Care Center",
            "speciality": "Retina Specialist",
            "distance_km": 2.3,
            "availability": "Available today",
            "slots": ["10:00 AM", "11:30 AM", "4:00 PM"]
        },
        {
            "name": "Global Eye & Diabetes Clinic",
            "speciality": "Ophthalmologist",
            "distance_km": 5.1,
            "availability": "Few slots left",
            "slots": ["2:00 PM", "3:30 PM"]
        }
    ],
    "Bengaluru": [
        {
            "name": "Namma Retina Hospital",
            "speciality": "Retina Specialist",
            "distance_km": 3.0,
            "availability": "Available tomorrow",
            "slots": ["9:30 AM", "1:00 PM", "6:00 PM"]
        }
    ],
    "Chennai": [
        {
            "name": "Chennai Vision Institute",
            "speciality": "Ophthalmologist",
            "distance_km": 4.2,
            "availability": "Available today",
            "slots": ["11:00 AM", "5:00 PM"]
        }
    ],
    "Other": [
        {
            "name": "Nearby Retina Care (Sample)",
            "speciality": "Ophthalmologist / Retina",
            "distance_km": 2.0,
            "availability": "Call to confirm",
            "slots": ["10:00 AM", "3:00 PM"]
        }
    ]
}


def get_demo_availability(city, severity):
    """
    Simulate 'real-time' availability based on city & severity.
    In real project, replace this function with API/DB calls.
    """
    if city not in HOSPITAL_DATA:
        city = "Other"

    hospitals = HOSPITAL_DATA[city]

    severity_score = STAGE_INFO[severity]["score"]
    random.shuffle(hospitals)

    if severity_score <= 1:
        urgency = "Routine checkup recommended within the next few weeks."
    elif severity_score == 2:
        urgency = "Please book an appointment within the next few days."
    else:
        urgency = "HIGH PRIORITY: Visit retina specialist as soon as possible."

    return hospitals, urgency


# ----------------- SIDEBAR -----------------
st.sidebar.title("⚙️ Controls & Info")

st.sidebar.image(
    "https://media.tenor.com/2roX3uxz_68AAAAC/eye-scan.gif",
    caption="AI Retina Scan Animation",
    use_container_width=True
)

st.sidebar.markdown(
    "This app uses an **AI model** to assist in screening for *Diabetic Retinopathy*."
)
st.sidebar.markdown(
    "> ⚠️ This tool is **not a replacement** for a professional diagnosis. "
    "Always consult a certified eye specialist."
)

st.sidebar.markdown("---")
with st.sidebar.expander("ℹ️ DR Stage Overview"):
    st.markdown(
        """
**No DR:** No signs of damage.  

**Mild:** Small changes, early stage.  

**Moderate:** Noticeable damage to blood vessels.  

**Severe:** Many blocked vessels, high risk for vision.  

**Proliferative:** New vessel growth, very high risk of vision loss.
"""
    )

st.sidebar.markdown("---")
st.sidebar.write("👨‍⚕️ For sudden vision loss, pain, or flashes of light, visit the **nearest hospital immediately.**")

# ----------------- HEADER SECTION -----------------
# We keep one centered header instead of columns, so the eye image is just below the title.
st.markdown('<div class="big-title">👁️ AI Diabetic Retinopathy Assistant</div>', unsafe_allow_html=True)

# ✅ Attractive eye image just below title
st.image(
    "https://images.unsplash.com/photo-1582719478250-c89cae4dc85b",
    width=320,
    caption="AI-powered Retina Health Screening"
)

st.markdown(
    '<p class="subtitle">Upload a retinal fundus image, get DR screening, personalised care advice, '
    'and demo doctor availability & appointments.</p>',
    unsafe_allow_html=True,
)

st.markdown("")

# ----------------- MAIN TABS -----------------
tab1, tab2 = st.tabs(["🧪 DR Screening", "🏥 Doctor & Appointment"])

# ================= TAB 1: DR SCREENING =================
with tab1:
    left_col, right_col = st.columns([1.25, 1])

    with left_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📤 Upload Retina Image")
        uploaded_file = st.file_uploader(
            "Upload fundus image (JPG/PNG)",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Fundus Image", use_container_width=True)

            # Preprocess
            img = image.resize((224, 224))
            img_arr = np.array(img) / 255.0
            img_arr = np.expand_dims(img_arr, axis=0)

            # Prediction
            with st.spinner("🔍 Analyzing image with AI model..."):
                preds = MODEL.predict(img_arr)
            idx = np.argmax(preds)
            confidence = float(np.max(preds) * 100)
            result = CLASS_NAMES[idx]

            # Store in session for Tab 2
            st.session_state["last_result"] = result
            st.session_state["last_confidence"] = confidence

            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("🧪 Prediction Result")

            col_a, col_b = st.columns(2)
            with col_a:
                st.success(f"Detected Stage: **{result}**")
            with col_b:
                st.info(f"Model Confidence: **{confidence:.2f}%**")

            # Risk meter
            stage_score = STAGE_INFO[result]["score"]
            st.markdown("**Overall DR Risk Level:**")
            st.progress((stage_score + 1) / 5)

            st.markdown(
                f"📝 **What this means:** {STAGE_INFO[result]['description']}"
            )

            rec = RECOMMENDATIONS[result]

            st.markdown("---")
            adv_col, prod_col = st.columns(2)

            with adv_col:
                st.subheader("🩺 General Medical Advice")
                for a in rec["advice"]:
                    st.markdown(f"- ✅ {a}")

            with prod_col:
                st.subheader("🛒 Suggested Support Products")
                for p in rec["products"]:
                    st.markdown(f"- 🔹 {p}")

            st.markdown("---")
            st.info(
                "ℹ️ This result is for **educational support only**. "
                "Always confirm with a certified ophthalmologist."
            )
            st.markdown("</div>", unsafe_allow_html=True)

        else:
            st.markdown("</div>", unsafe_allow_html=True)
            st.info("Please upload a retina image to begin the AI screening.")

    with right_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📊 Live Summary")

        if "last_result" in st.session_state:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Latest DR Stage", st.session_state["last_result"])
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Model Confidence", f"{st.session_state['last_confidence']:.2f}%")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.write("No predictions yet. Upload an image to see your results here.")

        st.image(
            "https://media.tenor.com/VR7V9iY-I2sAAAAC/eye-anime.gif",
            caption="Healthy Eye Animation",
            use_container_width=True
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("🧬 Risk Factors for DR")
        st.markdown(
            """
- Long duration of diabetes  
- Poor blood sugar control  
- High blood pressure  
- High cholesterol  
- Smoking  
"""
        )

        st.subheader("👁️ Eye Care Tips")
        st.markdown(
            """
- Do **annual comprehensive eye exams**  
- Control **blood sugar, blood pressure, and cholesterol**  
- Take regular breaks from screens (**20-20-20 rule**)  
- Follow a **balanced, eye-friendly diet** rich in leafy greens & omega-3s  
"""
        )
        st.markdown("</div>", unsafe_allow_html=True)

# ================= TAB 2: DOCTOR & APPOINTMENT =================
with tab2:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("Use this section to check **demo doctor availability** and book a **sample appointment**.")
    st.markdown("</div>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("🏥 Find Doctor / Hospital")

        default_stage = st.session_state.get("last_result", "No DR")
        severity = st.selectbox(
            "Predicted / Concerned DR Stage",
            CLASS_NAMES,
            index=CLASS_NAMES.index(default_stage)
        )

        city = st.selectbox(
            "Select city",
            list(HOSPITAL_DATA.keys()),
            index=0
        )

        if st.button("🔍 Check Real-time Availability"):
            hospitals, urgency = get_demo_availability(city, severity)

            st.markdown("---")
            st.markdown(f"⚠️ **Urgency Recommendation:** {urgency}")

            for h in hospitals:
                with st.container():
                    st.markdown("### 🏥 " + h["name"])
                    st.markdown(f"👨‍⚕️ **Speciality:** {h['speciality']}")
                    st.markdown(f"📍 Approx. Distance: **{h['distance_km']} km**")
                    st.markdown(f"🕒 Availability Status: **{h['availability']}**")

                    wait_time = random.choice(["15–30 min", "30–45 min", "45–60 min"])
                    st.caption(f"Estimated waiting time if you go now: {wait_time}")

                    if h["slots"]:
                        st.markdown("**Next Available Slots:** " + ", ".join(h["slots"]))
                    st.markdown("---")

            st.caption(
                "💡 These are **sample/demo hospitals**. "
                "In a real project, connect this section to a hospital API or database."
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📅 Book Appointment (Sample)")

        with st.form("appointment_form"):
            name = st.text_input("Patient Name")
            age = st.number_input("Age", min_value=1, max_value=120, value=40)
            phone = st.text_input("Mobile Number")
            city_form = st.selectbox("City", list(HOSPITAL_DATA.keys()), index=0, key="appt_city")
            stage_form = st.selectbox(
                "DR Stage (from report)",
                CLASS_NAMES,
                index=CLASS_NAMES.index(default_stage)
            )
            preferred_date = st.date_input(
                "Preferred Date",
                value=datetime.date.today()
            )

            preferred_time = st.selectbox(
                "Preferred Time Slot",
                ["10:00 AM", "11:30 AM", "1:00 PM", "3:00 PM", "5:30 PM"]
            )

            symptoms = st.text_area(
                "Any symptoms or notes for doctor (optional)",
                placeholder="Example: Blurry vision, floaters, difficulty seeing at night..."
            )

            submitted = st.form_submit_button("✅ Confirm Appointment")

        if submitted:
            if not name or not phone:
                st.error("Please fill at least **Patient Name** and **Mobile Number**.")
            else:
                st.success("🎉 Your appointment request has been recorded (Demo).")
                st.balloons()  # Simple animation

                st.markdown("### 📄 Appointment Summary")
                st.markdown(f"- 👤 **Name:** {name}")
                st.markdown(f"- 🎂 **Age:** {age}")
                st.markmarkdown = st.markdown  # (just to ensure no accidental typo use)
                st.markdown(f"- 📱 **Phone:** {phone}")
                st.markdown(f"- 🏙️ **City:** {city_form}")
                st.markdown(f"- 👁️ **DR Stage:** {stage_form}")
                st.markdown(f"- 📅 **Preferred Date:** {preferred_date.strftime('%d-%m-%Y')}")
                st.markdown(f"- 🕒 **Preferred Time:** {preferred_time}")
                if symptoms.strip():
                    st.markdown(f"- 📝 **Notes:** {symptoms}")
                else:
                    st.markdown("- 📝 **Notes:** (None)")

                st.info(
                    "This is a **demo booking** inside the project. "
                    "In a real system, this data would be saved to a database or sent to the hospital via API."
                )
        st.markdown("</div>", unsafe_allow_html=True)