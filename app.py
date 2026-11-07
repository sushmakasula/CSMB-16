
import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import re
import ipaddress
import joblib
import requests
import dns.resolver
import tldextract

from urllib.parse import urlparse
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datetime import datetime, timezone


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Content & Website Authenticity Detector",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 AI Content & Website Authenticity Detector")
st.write("Detect AI-generated content and suspicious websites")


# =========================================================
# 2. CONFIGURATION
# =========================================================

TEXT_MODEL_PATH = "./models/roberta_final"
WEBSITE_MODEL_PATH = "./models/website_dnn.pth"
SCALER_PATH = "./models/website_scaler.pkl"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TRUSTED_DOMAINS = {
    "chatgpt.com",
    "openai.com"
}

# Avoid requiring a live public suffix list download.
extract_domain = tldextract.TLDExtract(
    suffix_list_urls=()
)


# =========================================================
# 3. OFFICIAL DOMAIN CHECK
# =========================================================

def is_known_official_domain(hostname):

    if not hostname:
        return False

    hostname = hostname.lower().strip(".")

    return any(
        hostname == domain
        or hostname.endswith("." + domain)
        for domain in TRUSTED_DOMAINS
    )


# =========================================================
# 4. LOAD ROBERTA MODEL
# =========================================================

@st.cache_resource
def load_text_model():

    tokenizer = AutoTokenizer.from_pretrained(
        TEXT_MODEL_PATH,
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        TEXT_MODEL_PATH,
        local_files_only=True
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


# =========================================================
# 5. WEBSITE DNN ARCHITECTURE
# =========================================================

class WebsiteDNN(nn.Module):

    def __init__(self):

        super(WebsiteDNN, self).__init__()

        self.network = nn.Sequential(

            nn.Linear(15, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1)
        )

    def forward(self, x):

        return self.network(x)


# =========================================================
# 6. LOAD WEBSITE MODEL AND SCALER
# =========================================================

@st.cache_resource
def load_website_model():

    model = WebsiteDNN()

    checkpoint = torch.load(
        WEBSITE_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    scaler = joblib.load(SCALER_PATH)

    return model, scaler


# =========================================================
# 7. SESSION STATE
# =========================================================

if "history" not in st.session_state:

    st.session_state.history = []


# =========================================================
# 8. TEXT PREDICTION
# =========================================================

def predict_text(text):

    tokenizer, model = load_text_model()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    predicted_class = torch.argmax(probabilities).item()

    human_probability = probabilities[0].item()
    ai_probability = probabilities[1].item()

    return (
        predicted_class,
        human_probability,
        ai_probability
    )


# =========================================================
# 9. TEXT RESULT DISPLAY
# =========================================================

def display_text_result(
    predicted_class,
    human_probability,
    ai_probability
):

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Human-Written Probability",
            f"{human_probability * 100:.2f}%"
        )

    with col2:

        st.metric(
            "AI-Generated Probability",
            f"{ai_probability * 100:.2f}%"
        )

    st.subheader("🎯 Text Authenticity Result")

    if predicted_class == 1:

        st.error("🤖 AI-GENERATED CONTENT")

        st.write(
            f"AI detection confidence: "
            f"{ai_probability * 100:.2f}%"
        )

    else:

        st.success("📝 HUMAN-WRITTEN CONTENT")

        st.write(
            f"Human-written confidence: "
            f"{human_probability * 100:.2f}%"
        )


# =========================================================
# 10. DOMAIN INFORMATION
# =========================================================

def get_domain_information(hostname, url):

    extracted = extract_domain(hostname)

    if extracted.suffix:

        registered_domain = (
            extracted.domain + "." + extracted.suffix
        )

        subdomain = extracted.subdomain
        tld = extracted.suffix

        subdomain_count = (
            len(subdomain.split("."))
            if subdomain else 0
        )

    else:

        registered_domain = hostname
        subdomain = ""
        tld = "Not available"
        subdomain_count = 0

    parsed = urlparse(url)

    return {

        "Domain": hostname,

        "Registered domain": registered_domain,

        "TLD": tld,

        "HTTPS": (
            "Yes"
            if parsed.scheme.lower() == "https"
            else "No"
        ),

        "Subdomain": (
            subdomain if subdomain else "None"
        ),

        "Subdomain count": subdomain_count

    }


# =========================================================
# 11. RDAP DOMAIN REGISTRATION INFORMATION
# =========================================================

def get_domain_registration_info(hostname):

    result = {

        "Lookup status": "Not checked",

        "Registrar": "Not available",

        "Creation date": "Not available",

        "Expiration date": "Not available",

        "Domain age": "Not available",

        "Domain status": "Not available"

    }

    try:

        # Extract registered domain
        extracted = extract_domain(hostname)

        if not extracted.domain or not extracted.suffix:

            try:
                ipaddress.ip_address(hostname)

                result["Lookup status"] = (
                    "Registration lookup not applicable to IP address"
                )

            except ValueError:

                result["Lookup status"] = (
                    "Registered domain could not be identified"
                )

            return result

        registered_domain = (
            extracted.domain + "." + extracted.suffix
        )

        # RDAP endpoint
        rdap_url = (
            f"https://rdap.org/domain/{registered_domain}"
        )

        headers = {

            "Accept": "application/rdap+json",

            "User-Agent": "WebsiteAuthenticityDetector/1.0"

        }

        response = requests.get(
            rdap_url,
            headers=headers,
            timeout=15
        )

        if response.status_code == 404:

            result["Lookup status"] = (
                "Domain registration record not found"
            )

            return result

        response.raise_for_status()

        data = response.json()

        result["Lookup status"] = "Successful (RDAP)"

        # -------------------------------------------------
        # REGISTRAR INFORMATION
        # -------------------------------------------------

        def find_registrar(entities):

            for entity in entities or []:

                roles = entity.get("roles", [])

                if "registrar" in roles:

                    vcard = entity.get(
                        "vcardArray", []
                    )

                    if len(vcard) > 1:

                        for item in vcard[1]:

                            if (
                                len(item) >= 4
                                and item[0] == "fn"
                            ):

                                return str(item[3])

                    handle = entity.get("handle")

                    if handle:
                        return str(handle)

                nested = find_registrar(
                    entity.get("entities", [])
                )

                if nested:
                    return nested

            return None

        registrar = find_registrar(
            data.get("entities", [])
        )

        if registrar:

            result["Registrar"] = registrar

        # -------------------------------------------------
        # DATE INFORMATION
        # -------------------------------------------------

        registration_date = None
        expiration_date = None

        for event in data.get("events", []):

            action = event.get(
                "eventAction", ""
            ).lower()

            event_date = event.get("eventDate")

            if action in [
                "registration",
                "registered"
            ]:

                registration_date = event_date

            elif action in [
                "expiration",
                "expiry"
            ]:

                expiration_date = event_date

        def parse_date(date_string):

            if not date_string:
                return None

            try:

                parsed = datetime.fromisoformat(
                    date_string.replace(
                        "Z", "+00:00"
                    )
                )

                if parsed.tzinfo is None:

                    parsed = parsed.replace(
                        tzinfo=timezone.utc
                    )

                return parsed

            except (ValueError, TypeError):

                return None

        creation = parse_date(registration_date)

        expiration = parse_date(expiration_date)

        # Creation date and domain age
        if creation:

            result["Creation date"] = (
                creation.strftime("%Y-%m-%d")
            )

            age_days = (
                datetime.now(timezone.utc) - creation
            ).days

            if age_days >= 0:

                years = age_days // 365
                remaining_days = age_days % 365

                result["Domain age"] = (
                    f"{years} years, {remaining_days} days"
                )

        # Expiration date
        if expiration:

            result["Expiration date"] = (
                expiration.strftime("%Y-%m-%d")
            )

        # -------------------------------------------------
        # DOMAIN STATUS
        # -------------------------------------------------

        statuses = data.get("status", [])

        if statuses:

            result["Domain status"] = ", ".join(
                statuses
            )

        return result

    except requests.exceptions.Timeout:

        result["Lookup status"] = (
            "RDAP request timed out"
        )

    except requests.exceptions.ConnectionError:

        result["Lookup status"] = (
            "Network connection failed"
        )

    except requests.exceptions.HTTPError as error:

        result["Lookup status"] = (
            f"RDAP HTTP error: {error}"
        )

    except Exception as error:

        result["Lookup status"] = (
            f"Lookup failed: {type(error).__name__}"
        )

    return result


# =========================================================
# 12. DNS INFORMATION
# =========================================================

def get_dns_information(domain):

    record_types = [
        "A",
        "AAAA",
        "NS",
        "MX",
        "TXT",
        "CAA"
    ]

    dns_information = {}

    for record_type in record_types:

        try:

            answers = dns.resolver.resolve(
                domain,
                record_type,
                lifetime=5
            )

            records = []

            for answer in answers:

                records.append(str(answer))

            dns_information[record_type] = records

        except Exception:

            dns_information[record_type] = []

    return dns_information


# =========================================================
# 13. WEBSITE FEATURE EXTRACTION
# =========================================================

def extract_domain_features(url):

    parsed_url = urlparse(url)

    hostname = parsed_url.hostname

    if not hostname:

        raise ValueError(
            "Invalid URL or missing hostname."
        )

    hostname = hostname.lower().strip(".")

    path = parsed_url.path or ""
    query = parsed_url.query or ""

    # 1. URL length
    url_length = len(url)

    # 2. Domain length
    domain_length = len(hostname)

    # 3. Digit count
    digit_count = sum(
        char.isdigit() for char in url
    )

    # 4. Hyphen count
    hyphen_count = url.count("-")

    # 5. Dot count
    dot_count = url.count(".")

    # 6. HTTPS
    https = int(
        parsed_url.scheme.lower() == "https"
    )

    # 7. Subdomain count
    extracted = extract_domain(hostname)

    subdomain_count = (
        len(extracted.subdomain.split("."))
        if extracted.subdomain else 0
    )

    # 8. Suspicious words
    suspicious_words = [

        "login",
        "verify",
        "secure",
        "account",
        "update",
        "banking",
        "signin",
        "password",
        "confirm",
        "free",
        "gift",
        "bonus"

    ]

    suspicious_word = int(
        any(
            word in url.lower()
            for word in suspicious_words
        )
    )

    # 9. Common TLD
    common_tlds = [
        "com",
        "org",
        "net",
        "edu",
        "gov",
        "in",
        "co",
        "uk"
    ]

    tld = extracted.suffix

    common_tld = int(
        tld in common_tlds
    )

    # 10. Special character count
    special_character_count = sum(
        not char.isalnum() and char not in ".-"
        for char in url
    )

    # 11. Path length
    path_length = len(path)

    # 12. Query length
    query_length = len(query)

    # 13. URL depth
    url_depth = len([
        item for item in path.split("/")
        if item
    ])

    # 14. @ symbol
    has_at_symbol = int(
        "@" in url
    )

    # 15. IP address detection
    try:

        ipaddress.ip_address(hostname)

        has_ip_address = 1

    except ValueError:

        has_ip_address = 0

    features = [

        url_length,
        domain_length,
        digit_count,
        hyphen_count,
        dot_count,
        https,
        subdomain_count,
        suspicious_word,
        common_tld,
        special_character_count,
        path_length,
        query_length,
        url_depth,
        has_at_symbol,
        has_ip_address

    ]

    return np.array(
        features,
        dtype=np.float32
    ), hostname


# =========================================================
# 14. TABS
# =========================================================

text_tab, website_tab, history_tab, info_tab = st.tabs(

    [
        "📝 Text Analysis",
        "🌐 Website Authenticity",
        "🕒 History",
        "📚 Project Information"
    ]

)


# =========================================================
# 15. TEXT ANALYSIS TAB
# =========================================================

with text_tab:

    st.header("📝 AI-Generated Text Detection")

    st.write(
        "Enter text to identify whether it is "
        "Human-Written or AI-Generated."
    )

    user_text = st.text_area(
        "Enter your text:",
        height=200,
        placeholder="Paste your text here..."
    )

    if st.button(
        "🔍 Analyze Text",
        key="analyze_text"
    ):

        if not user_text.strip():

            st.warning(
                "Please enter some text."
            )

        else:

            try:

                with st.spinner(
                    "Analyzing text..."
                ):

                    (
                        predicted_class,
                        human_probability,
                        ai_probability
                    ) = predict_text(user_text)

                display_text_result(
                    predicted_class,
                    human_probability,
                    ai_probability
                )

                result = (
                    "AI-Generated"
                    if predicted_class == 1
                    else "Human-Written"
                )

                confidence = max(
                    human_probability,
                    ai_probability
                )

                st.session_state.history.append({

                    "Time": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),

                    "Type": "Text",

                    "Input": user_text[:70],

                    "Result": result,

                    "Confidence": (
                        f"{confidence * 100:.2f}%"
                    )

                })

            except Exception as error:

                st.error(
                    f"Text model error: {error}"
                )


# =========================================================
# 16. WEBSITE AUTHENTICITY TAB
# =========================================================

with website_tab:

    st.header(
        "🌐 Website Authenticity Detection"
    )

    st.write(
        "Enter a website URL. The system analyzes URL "
        "characteristics using a Deep Neural Network "
        "and collects supplementary WHOIS and DNS information."
    )

    website_url = st.text_input(
        "Website URL:",
        placeholder="https://example.com"
    )

    if st.button(
        "🔍 Analyze Website",
        key="analyze_website"
    ):

        if not website_url.strip():

            st.warning(
                "Please enter a website URL."
            )

        else:

            try:

                clean_url = website_url.strip()

                if not re.match(
                    r"^https?://",
                    clean_url,
                    re.IGNORECASE
                ):

                    clean_url = (
                        "https://" + clean_url
                    )

                parsed = urlparse(clean_url)

                hostname = parsed.hostname

                if not hostname:

                    st.error(
                        "Invalid website URL."
                    )

                    st.stop()

                # -----------------------------------------
                # DOMAIN INFORMATION
                # -----------------------------------------

                st.success(
                    "✅ URL feature extraction completed."
                )

                official_domain = (
                    is_known_official_domain(hostname)
                )

                st.subheader(
                    "🌐 Domain Information"
                )

                domain_info = get_domain_information(
                    hostname,
                    clean_url
                )

                for key, value in domain_info.items():

                    st.write(
                        f"**{key}:** {value}"
                    )

                # -----------------------------------------
                # RDAP REGISTRATION INFORMATION
                # -----------------------------------------

                st.divider()

                st.subheader(
                    "🧾 WHOIS Domain Registration Details"
                )

                with st.spinner(
                    "Retrieving domain registration information..."
                ):

                    registration_info = (
                        get_domain_registration_info(
                            hostname
                        )
                    )

                for key, value in registration_info.items():

                    st.write(
                        f"**{key}:** {value}"
                    )

                if registration_info["Lookup status"] != "Successful (RDAP)":

                    st.warning(
                        "Domain registration information could not "
                        "be retrieved. This does not mean the "
                        "website is malicious."
                    )

                # -----------------------------------------
                # DNS INFORMATION
                # -----------------------------------------

                st.divider()

                st.subheader(
                    "🌐 DNS Records"
                )

                with st.spinner(
                    "Retrieving DNS records..."
                ):

                    dns_information = (
                        get_dns_information(hostname)
                    )

                dns_names = {

                    "A": "A records (IPv4)",

                    "AAAA": "AAAA records (IPv6)",

                    "NS": "Name servers (NS)",

                    "MX": "Mail servers (MX)",

                    "TXT": "TXT records",

                    "CAA": "CAA records"

                }

                for record_type, label in dns_names.items():

                    records = dns_information[record_type]

                    if records:

                        st.write(
                            f"**{label}:** "
                            + "; ".join(records[:5])
                        )

                        if len(records) > 5:

                            st.caption(
                                f"+ {len(records) - 5} more"
                            )

                    else:

                        st.write(
                            f"**{label}:** No record"
                        )

                st.info(
                    "WHOIS and DNS are supplementary domain-intelligence "
                    "checks. Missing records or hidden registration "
                    "details do not alone prove that a website is malicious."
                )

                # -----------------------------------------
                # DNN ANALYSIS
                # -----------------------------------------

                st.divider()

                st.subheader(
                    "🧠 Deep Learning Analysis"
                )

                with st.spinner(
                    "Analyzing website using DNN..."
                ):

                    features, hostname = (
                        extract_domain_features(clean_url)
                    )

                    website_model, scaler = (
                        load_website_model()
                    )

                    scaled_features = scaler.transform(
                        features.reshape(1, -1)
                    )

                    input_tensor = torch.tensor(
                        scaled_features,
                        dtype=torch.float32
                    ).to(DEVICE)

                    with torch.no_grad():

                        output = website_model(
                            input_tensor
                        )

                        fake_probability = torch.sigmoid(
                            output
                        ).item()

                        genuine_probability = (
                            1 - fake_probability
                        )

                # -----------------------------------------
                # DNN PREDICTION
                # -----------------------------------------

                if fake_probability >= 0.5:

                    dnn_prediction = (
                        "Suspicious / Fake"
                    )

                else:

                    dnn_prediction = (
                        "Genuine / Legitimate"
                    )

                if official_domain:

                    website_result = (
                        "Known Official Domain"
                    )

                    website_confidence = (
                        genuine_probability
                    )

                else:

                    website_result = dnn_prediction

                    website_confidence = (
                        fake_probability
                        if fake_probability >= 0.5
                        else genuine_probability
                    )

                # -----------------------------------------
                # FINAL RESULT
                # -----------------------------------------

                st.divider()

                st.subheader(
                    "🎯 Website Authenticity Result"
                )

                if official_domain:

                    st.success(
                        "✅ KNOWN OFFICIAL DOMAIN"
                    )

                    st.info(
                        "This hostname matches a configured "
                        "OpenAI or ChatGPT official domain."
                    )

                elif dnn_prediction == "Suspicious / Fake":

                    st.error(
                        "🔴 SUSPICIOUS / FAKE WEBSITE"
                    )

                else:

                    st.success(
                        "🟢 GENUINE / LEGITIMATE WEBSITE"
                    )

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "Genuine Probability",
                        f"{genuine_probability * 100:.2f}%"
                    )

                with col2:

                    st.metric(
                        "Fake Probability",
                        f"{fake_probability * 100:.2f}%"
                    )

                with col3:

                    st.metric(
                        "DNN Prediction",
                        (
                            "Suspicious"
                            if fake_probability >= 0.5
                            else "Genuine"
                        )
                    )

                if official_domain:

                    st.caption(
                        "The official-domain match is a separate "
                        "hostname check. The DNN probabilities "
                        "remain unchanged. This match does not "
                        "guarantee that every page or link is safe."
                    )

                # -----------------------------------------
                # RISK DISTRIBUTION
                # -----------------------------------------

                st.divider()

                st.subheader(
                    "📊 Website Risk Distribution"
                )

                st.write(
                    f"🟢 Genuine — "
                    f"{genuine_probability * 100:.2f}%"
                )

                st.progress(
                    float(genuine_probability)
                )

                st.write(
                    f"🔴 Fake/Suspicious — "
                    f"{fake_probability * 100:.2f}%"
                )

                st.progress(
                    float(fake_probability)
                )

                # -----------------------------------------
                # DNN INPUT FEATURES
                # -----------------------------------------

                st.divider()

                with st.expander(
                    "🧠 DNN Input Features"
                ):

                    feature_names = [

                        "url_length",
                        "domain_length",
                        "digit_count",
                        "hyphen_count",
                        "dot_count",
                        "https",
                        "subdomain_count",
                        "suspicious_word",
                        "common_tld",
                        "special_character_count",
                        "path_length",
                        "query_length",
                        "url_depth",
                        "has_at_symbol",
                        "has_ip_address"

                    ]

                    for name, value in zip(
                        feature_names,
                        features
                    ):

                        st.write(
                            f"**{name}:** {value}"
                        )

                # -----------------------------------------
                # HISTORY
                # -----------------------------------------

                st.session_state.history.append({

                    "Time": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),

                    "Type": "Website",

                    "Input": clean_url[:70],

                    "Result": website_result,

                    "Confidence": (
                        f"{website_confidence * 100:.2f}%"
                    )

                })

            except Exception as error:

                st.error(
                    f"Website analysis error: {error}"
                )


# =========================================================
# 17. HISTORY TAB
# =========================================================

with history_tab:

    st.header("🕒 Analysis History")

    if st.session_state.history:

        for item in reversed(
            st.session_state.history
        ):

            result = item["Result"]

            if result == "Suspicious / Fake":

                icon = "🔴"

            elif result == "AI-Generated":

                icon = "🤖"

            else:

                icon = "🟢"

            st.write(
                f"{icon} **{item['Type']}** — "
                f"{result} — {item['Confidence']}"
            )

            st.caption(
                f"{item['Time']} | {item['Input']}"
            )

            st.divider()

        if st.button("🗑️ Clear History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info(
            "No analysis history available."
        )


# =========================================================
# 18. PROJECT INFORMATION
# =========================================================

with info_tab:

    st.header("📚 Project Information")

    st.subheader("Project Title")

    st.write(
        "AI Content & Website Authenticity Detection System"
    )

    st.subheader("Models Used")

    st.write(
        "1. RoBERTa — AI-generated text detection."
    )

    st.write(
        "2. Deep Neural Network — Website authenticity prediction."
    )

    st.subheader("Additional Technologies")

    st.write(
        "• RDAP — Domain registration information."
    )

    st.write(
        "• DNS — Domain record analysis."
    )

    st.write(
        "• Official-domain matching — Configured domain-name check."
    )

    st.write(
        "• Streamlit — Interactive user interface."
    )

    st.warning(
        "Website authenticity predictions are probabilistic. "
        "WHOIS, RDAP, DNS and URL features provide signals, "
        "but cannot guarantee that a website is safe or fraudulent."
    )


# =========================================================
# 19. FOOTER
# =========================================================

st.divider()

st.caption(
    "AI Content & Website Authenticity Detection System"
)
