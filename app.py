import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import re
import ipaddress
import socket
import joblib
import requests
import dns.resolver
import dns.exception
import tldextract

from urllib.parse import urlparse, urljoin
from bs4 import BeautifulSoup
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datetime import datetime, timezone
from lime.lime_text import LimeTextExplainer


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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRUSTED_DOMAINS = {"chatgpt.com", "openai.com"}

MAX_HTML_BYTES = 3 * 1024 * 1024
MAX_IMAGE_BYTES = 2 * 1024 * 1024

extract_domain = tldextract.TLDExtract(suffix_list_urls=())


# =========================================================
# 3. OFFICIAL DOMAIN CHECK
# =========================================================

def is_known_official_domain(hostname):
    if not hostname:
        return False

    hostname = hostname.lower().strip(".")
    return any(
        hostname == domain or hostname.endswith("." + domain)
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

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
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

    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    predicted_class = torch.argmax(probabilities).item()
    human_probability = probabilities[0].item()
    ai_probability = probabilities[1].item()

    return predicted_class, human_probability, ai_probability



# =========================================================
# 8A. LIME EXPLAINABLE AI - IMPROVED VERSION
# =========================================================

@st.cache_resource
def load_lime_explainer():
    return LimeTextExplainer(
        class_names=["Human-Written", "AI-Generated"],
        bow=True,
        random_state=42
    )


def predict_text_probabilities(texts):
    """Return Human and AI probabilities for LIME samples."""

    tokenizer, model = load_text_model()

    batch_size = 16
    all_probabilities = []

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]

        inputs = tokenizer(
            batch_texts,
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
            probabilities = torch.softmax(outputs.logits, dim=1)

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

    return np.asarray(all_probabilities, dtype=np.float64)


def explain_text_with_lime(text, predicted_class):
    """Generate a more detailed local LIME explanation."""

    explainer = load_lime_explainer()

    explanation = explainer.explain_instance(
        text_instance=text,
        classifier_fn=predict_text_probabilities,
        labels=[predicted_class],
        num_features=10,
        num_samples=2000,
        feature_selection="none"
    )

    return explanation.as_list(label=predicted_class)


def display_lime_explanation(explanation, predicted_class):
    st.divider()
    st.subheader("🔍 Explainable AI - LIME Analysis")

    predicted_label = (
        "AI-Generated"
        if predicted_class == 1
        else "Human-Written"
    )

    st.write(
        f"LIME explanation for the predicted class: **{predicted_label}**"
    )

    st.write(
        "Positive contributions support the predicted class; "
        "negative contributions oppose it."
    )

    if not explanation:
        st.info(
            "LIME could not identify influential words for this text."
        )
        return

    meaningful_weights = [
        (word, weight)
        for word, weight in explanation
        if abs(weight) >= 0.000001
    ]

    if not meaningful_weights:
        st.warning(
            "LIME generated the explanation, but the word contributions "
            "are extremely small. The model may be producing similar "
            "predictions for the perturbed text samples."
        )

    for word, weight in explanation:

        if weight > 0:
            st.success(
                f"**{word}** — Supports {predicted_label} "
                f"(contribution: {weight:.6f})"
            )

        elif weight < 0:
            st.warning(
                f"**{word}** — Opposes {predicted_label} "
                f"(contribution: {weight:.6f})"
            )

        else:
            st.write(
                f"**{word}** — No measurable contribution "
                f"(contribution: {weight:.6f})"
            )

    st.caption(
        "LIME is a local approximation of the model's behaviour "
        "for this input. It does not prove authorship or reveal "
        "the model's complete internal reasoning."
    )


# =========================================================
# 9. TEXT RESULT DISPLAY
# =========================================================

def display_text_result(predicted_class, human_probability, ai_probability):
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
        st.write(f"AI detection confidence: {ai_probability * 100:.2f}%")
    else:
        st.success("📝 HUMAN-WRITTEN CONTENT")
        st.write(f"Human-written confidence: {human_probability * 100:.2f}%")


# =========================================================
# 10. DOMAIN INFORMATION
# =========================================================

def get_domain_information(hostname, url):
    extracted = extract_domain(hostname)

    if extracted.suffix:
        registered_domain = extracted.domain + "." + extracted.suffix
        subdomain = extracted.subdomain
        tld = extracted.suffix
        subdomain_count = len(subdomain.split(".")) if subdomain else 0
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
        "HTTPS": "Yes" if parsed.scheme.lower() == "https" else "No",
        "Subdomain": subdomain if subdomain else "None",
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

        registered_domain = extracted.domain + "." + extracted.suffix
        rdap_url = f"https://rdap.org/domain/{registered_domain}"

        headers = {
            "Accept": "application/rdap+json",
            "User-Agent": "WebsiteAuthenticityDetector/1.0"
        }

        response = requests.get(rdap_url, headers=headers, timeout=15)
        if response.status_code == 404:
            result["Lookup status"] = "Domain registration record not found"
            return result

        response.raise_for_status()
        data = response.json()
        result["Lookup status"] = "Successful (RDAP)"

        def find_registrar(entities):
            for entity in entities or []:
                roles = entity.get("roles", [])

                if "registrar" in roles:
                    vcard = entity.get("vcardArray", [])
                    if len(vcard) > 1:
                        for item in vcard[1]:
                            if len(item) >= 4 and item[0] == "fn":
                                return str(item[3])

                    handle = entity.get("handle")
                    if handle:
                        return str(handle)

                nested = find_registrar(entity.get("entities", []))
                if nested:
                    return nested

            return None

        registrar = find_registrar(data.get("entities", []))
        if registrar:
            result["Registrar"] = registrar

        registration_date = None
        expiration_date = None

        for event in data.get("events", []):
            action = event.get("eventAction", "").lower()
            event_date = event.get("eventDate")

            if action in ["registration", "registered"]:
                registration_date = event_date
            elif action in ["expiration", "expiry"]:
                expiration_date = event_date

        def parse_date(date_string):
            if not date_string:
                return None

            try:
                parsed = datetime.fromisoformat(
                    date_string.replace("Z", "+00:00")
                )
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                return parsed
            except (ValueError, TypeError):
                return None

        creation = parse_date(registration_date)
        expiration = parse_date(expiration_date)

        if creation:
            result["Creation date"] = creation.strftime("%Y-%m-%d")
            age_days = (datetime.now(timezone.utc) - creation).days

            if age_days >= 0:
                years = age_days // 365
                remaining_days = age_days % 365
                result["Domain age"] = f"{years} years, {remaining_days} days"

        if expiration:
            result["Expiration date"] = expiration.strftime("%Y-%m-%d")

        statuses = data.get("status", [])
        if statuses:
            result["Domain status"] = ", ".join(statuses)

        return result

    except requests.exceptions.Timeout:
        result["Lookup status"] = "RDAP request timed out"
    except requests.exceptions.ConnectionError:
        result["Lookup status"] = "Network connection failed"
    except requests.exceptions.HTTPError as error:
        result["Lookup status"] = f"RDAP HTTP error: {error}"
    except Exception as error:
        result["Lookup status"] = f"Lookup failed: {type(error).__name__}"

    return result


# =========================================================
# 12. DNS INFORMATION
# =========================================================

def get_dns_information(domain):
    record_types = ["A", "AAAA", "NS", "MX", "TXT", "CAA"]
    dns_information = {}

    for record_type in record_types:
        try:
            answers = dns.resolver.resolve(
                domain,
                record_type,
                lifetime=5
            )
            dns_information[record_type] = [str(answer) for answer in answers]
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
        raise ValueError("Invalid URL or missing hostname.")

    hostname = hostname.lower().strip(".")
    path = parsed_url.path or ""
    query = parsed_url.query or ""

    url_length = len(url)
    domain_length = len(hostname)
    digit_count = sum(char.isdigit() for char in url)
    hyphen_count = url.count("-")
    dot_count = url.count(".")
    https = int(parsed_url.scheme.lower() == "https")

    extracted = extract_domain(hostname)
    subdomain_count = (
        len(extracted.subdomain.split("."))
        if extracted.subdomain else 0
    )

    suspicious_words = [
        "login", "verify", "secure", "account", "update", "banking",
        "signin", "password", "confirm", "free", "gift", "bonus"
    ]

    suspicious_word = int(
        any(word in url.lower() for word in suspicious_words)
    )

    common_tlds = ["com", "org", "net", "edu", "gov", "in", "co", "uk"]
    tld = extracted.suffix
    common_tld = int(tld in common_tlds)

    special_character_count = sum(
        not char.isalnum() and char not in ".-"
        for char in url
    )

    path_length = len(path)
    query_length = len(query)
    url_depth = len([item for item in path.split("/") if item])
    has_at_symbol = int("@" in url)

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

    return np.array(features, dtype=np.float32), hostname


# =========================================================
# 14. SAFE WEBSITE CONTENT EXTRACTION
# =========================================================

def resolve_public_host_addresses(hostname):
    """Resolve a hostname; return all discovered IPv4/IPv6 addresses."""

    try:
        return [str(ipaddress.ip_address(hostname))]
    except ValueError:
        pass

    addresses = set()

    # First use the operating system's configured DNS.
    try:
        results = socket.getaddrinfo(
            hostname,
            None,
            family=socket.AF_UNSPEC,
            type=socket.SOCK_STREAM
        )
        for item in results:
            try:
                addresses.add(str(ipaddress.ip_address(item[4][0])))
            except ValueError:
                continue
    except (socket.gaierror, OSError, ValueError):
        pass

    if addresses:
        return sorted(addresses)

    # Fallback to public DNS resolvers.
    for nameserver in ("1.1.1.1", "8.8.8.8"):
        try:
            resolver = dns.resolver.Resolver(configure=False)
            resolver.nameservers = [nameserver]
            resolver.timeout = 2.5
            resolver.lifetime = 4

            for record_type in ("A", "AAAA"):
                try:
                    answers = resolver.resolve(
                        hostname,
                        record_type,
                        raise_on_no_answer=False
                    )

                    if answers.rrset:
                        for answer in answers:
                            try:
                                addresses.add(
                                    str(ipaddress.ip_address(str(answer)))
                                )
                            except ValueError:
                                continue
                except (
                    dns.resolver.NoAnswer,
                    dns.resolver.NXDOMAIN,
                    dns.resolver.NoNameservers,
                    dns.exception.Timeout
                ):
                    continue

            if addresses:
                return sorted(addresses)

        except Exception:
            continue

    # Last DNS fallback: Cloudflare DNS-over-HTTPS.
    # Certificate verification remains enabled.
    for record_type in ("A", "AAAA"):
        try:
            response = requests.get(
                "https://1.1.1.1/dns-query",
                params={"name": hostname, "type": record_type},
                headers={
                    "Accept": "application/dns-json",
                    "Host": "cloudflare-dns.com"
                },
                timeout=6
            )
            response.raise_for_status()

            payload = response.json()
            for answer in payload.get("Answer", []):
                value = str(answer.get("data", "")).strip()
                try:
                    addresses.add(str(ipaddress.ip_address(value)))
                except ValueError:
                    continue

        except (requests.RequestException, ValueError, TypeError):
            continue

    return sorted(addresses)


def is_public_web_host(hostname):
    """Reject localhost, private, link-local and reserved destinations."""

    if not hostname:
        return False

    addresses = resolve_public_host_addresses(hostname)

    if not addresses:
        return False

    # Reject the host if any discovered address is not globally routable.
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address)
            if not ip.is_global:
                return False
        except ValueError:
            return False

    return True


def read_limited_response(response, max_bytes):
    """Read decoded response chunks without exceeding max_bytes."""

    chunks = []
    total = 0

    for chunk in response.iter_content(chunk_size=64 * 1024):
        if not chunk:
            continue

        total += len(chunk)

        if total > max_bytes:
            raise ValueError(
                f"Downloaded content exceeds the {max_bytes // (1024 * 1024)} MB limit."
            )

        chunks.append(chunk)

    return b"".join(chunks)


def fetch_public_page(url):
    """
    Fetch a public HTML page and validate every redirect destination.
    iter_content decodes supported HTTP compression before HTML parsing.
    """

    current_url = url

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
        ),
        "Accept-Language": "en-US,en;q=0.9,te;q=0.8"
    }

    for _ in range(6):
        parsed = urlparse(current_url)

        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(
                "Only valid HTTP/HTTPS website URLs are supported."
            )

        if not is_public_web_host(parsed.hostname):
            raise ValueError(
                "DNS lookup failed or the hostname resolved to a non-public IP. "
                "Check your internet/DNS connection and try again."
            )

        response = requests.get(
            current_url,
            headers=headers,
            timeout=(8, 18),
            allow_redirects=False,
            stream=True
        )

        try:
            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get("Location")

                if not location:
                    raise ValueError("The website returned an invalid redirect.")

                current_url = urljoin(current_url, location)
                continue

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            if (
                "text/html" not in content_type
                and "application/xhtml+xml" not in content_type
            ):
                raise ValueError("The URL did not return an HTML webpage.")

            content = read_limited_response(response, MAX_HTML_BYTES)

            if not content:
                raise ValueError("The website returned an empty webpage.")

            return content, current_url

        finally:
            response.close()

    raise ValueError(
        "Too many website redirects. Enter the final page URL."
    )


def fetch_rendered_page(url):
    """Optionally render JavaScript-heavy pages when Playwright is installed."""

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None, None, "Playwright is not installed."

    parsed = urlparse(url)

    if not parsed.hostname or not is_public_web_host(parsed.hostname):
        return None, None, (
            "DNS lookup failed or the hostname resolved to a non-public IP."
        )

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)

            page = browser.new_page(
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0.0.0 Safari/537.36"
                )
            )

            # Block browser requests to local/private network destinations.
            def validate_navigation(route):
                target = urlparse(route.request.url)

                if target.scheme not in ("http", "https"):
                    route.abort()
                elif target.hostname and is_public_web_host(target.hostname):
                    route.continue_()
                else:
                    route.abort()

            page.route("**/*", validate_navigation)

            page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=25000
            )

            try:
                page.wait_for_load_state("networkidle", timeout=7000)
            except Exception:
                pass

            page.wait_for_timeout(1500)

            rendered_html = page.content()
            final_url = page.url

            browser.close()
            return rendered_html, final_url, None

    except Exception as error:
        return None, None, str(error)


def make_soup(html):
    """Parse HTML bytes and use the declared/apparent encoding when available."""

    soup = BeautifulSoup(html, "html.parser")

    # Requests/BeautifulSoup normally detect the charset from HTML metadata.
    # If the response was decoded to text by an upstream layer, parse directly.
    return soup


def clean_visible_text(value):
    """Normalize visible webpage text, including letter-by-letter spans."""
    if not value:
        return ""

    value = str(value)
    value = value.replace("\u00a0", " ")
    value = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", value)
    value = re.sub(r"\s+", " ", value).strip()

    # Do not insert spaces between every inline HTML span during extraction.
    # The caller uses get_text("", strip=False), preserving real word spaces
    # while joining decorative one-character spans.
    value = re.sub(r"\s+([,.;:!?])", r"\1", value)
    value = re.sub(r"([,.;:!?])(?=[A-Za-z])", r"\1 ", value)
    return value.strip()


def _srcset_candidates(srcset):
    """Return srcset URLs ordered by declared width/density, largest first."""
    candidates = []
    for item in (srcset or "").split(","):
        parts = item.strip().split()
        if not parts:
            continue
        url = parts[0]
        descriptor = parts[1] if len(parts) > 1 else "1x"
        score = 1.0
        try:
            if descriptor.endswith("w"):
                score = float(descriptor[:-1])
            elif descriptor.endswith("x"):
                score = float(descriptor[:-1]) * 1000
        except ValueError:
            pass
        candidates.append((score, url))
    return [url for _, url in sorted(candidates, reverse=True)]


def extract_page_image_urls(soup, page_url, limit=16):
    """Collect ordinary, lazy-loaded, responsive and social-preview images."""
    found = []

    def add(candidate):
        if not candidate:
            return
        candidate = str(candidate).strip().strip('"\'')
        if not candidate or candidate.startswith(("data:", "blob:", "javascript:")):
            return
        absolute = urljoin(page_url, candidate)
        parsed = urlparse(absolute)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return
        # Ignore tracking pixels and duplicate URLs.
        if absolute not in found:
            found.append(absolute)

    for meta in soup.find_all("meta"):
        key = (meta.get("property") or meta.get("name") or "").lower()
        if key in ("og:image", "og:image:url", "twitter:image", "twitter:image:src"):
            add(meta.get("content"))

    for image_tag in soup.find_all(["img", "source"]):
        for attribute in (
            "src", "data-src", "data-original", "data-lazy-src",
            "data-original-src", "data-image", "data-url", "data-lazy"
        ):
            add(image_tag.get(attribute))

        for candidate in _srcset_candidates(
            image_tag.get("srcset") or image_tag.get("data-srcset")
        ):
            add(candidate)

    # Background images used by hero sections and image cards.
    for element in soup.find_all(style=True):
        style = element.get("style", "")
        for match in re.findall(r"url\((?:['\"])?(.*?)(?:['\"])?\)", style, flags=re.I):
            add(match)

    return found[:limit]


def fetch_public_image(image_url):
    """Download an image with public-host and redirect checks at every hop."""
    current_url = image_url
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8"
    }

    for _ in range(5):
        parsed = urlparse(current_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return None
        if not is_public_web_host(parsed.hostname):
            return None

        response = requests.get(
            current_url,
            headers=headers,
            timeout=(5, 10),
            allow_redirects=False,
            stream=True
        )
        try:
            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get("Location")
                if not location:
                    return None
                current_url = urljoin(current_url, location)
                continue

            if response.status_code != 200:
                return None

            content_type = response.headers.get("Content-Type", "").lower()
            if content_type and not content_type.startswith("image/"):
                return None

            image_bytes = read_limited_response(response, MAX_IMAGE_BYTES)
            if not image_bytes:
                return None

            # Basic file-signature check prevents HTML error pages being shown
            # as images when a server omits or misreports Content-Type.
            valid_signature = (
                image_bytes.startswith(b"\xff\xd8\xff")
                or image_bytes.startswith(b"\x89PNG\r\n\x1a\n")
                or image_bytes.startswith((b"GIF87a", b"GIF89a"))
                or (image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP")
                or image_bytes.lstrip().startswith(b"<svg")
                or b"<svg" in image_bytes[:512].lower()
            )
            return image_bytes if valid_signature else None
        finally:
            response.close()

    return None


def display_website_content(url):
    """Show cleaned headings/paragraphs and accessible page images."""
    try:
        html, final_url = fetch_public_page(url)
        soup = make_soup(html)

        # Render JavaScript-heavy pages when their initial HTML has little text.
        initial_text = clean_visible_text(soup.get_text("", strip=False))
        initial_paragraphs = [
            clean_visible_text(tag.get_text("", strip=False))
            for tag in soup.find_all(["p", "article", "main"])
        ]
        initial_paragraphs = [item for item in initial_paragraphs if len(item) >= 45]

        if len(initial_text) < 250 or not initial_paragraphs:
            rendered_html, rendered_url, render_error = fetch_rendered_page(final_url)
            if rendered_html:
                html = rendered_html
                final_url = rendered_url or final_url
                soup = make_soup(html)
            elif render_error:
                st.caption(
                    "This page may require JavaScript rendering. "
                    "Showing the readable text available in the server response."
                )

        # Capture image metadata before removing non-content elements.
        image_urls = extract_page_image_urls(soup, final_url)

        for element in soup([
            "script", "style", "noscript", "iframe", "form",
            "nav", "footer", "header", "svg"
        ]):
            element.decompose()

        page_title = clean_visible_text(
            soup.title.get_text("", strip=False) if soup.title else "Website page"
        ) or "Website page"
        st.markdown(f"### 📄 {page_title}")

        if final_url != url:
            st.caption(f"Final page: {final_url}")

        headings = []
        for tag in soup.find_all(["h1", "h2", "h3"]):
            value = clean_visible_text(tag.get_text("", strip=False))
            if value and value not in headings:
                headings.append(value)

        # Prefer main/article content, but fall back to the full document.
        content_roots = soup.find_all(["main", "article"])
        search_roots = content_roots if content_roots else [soup]
        paragraphs = []

        for root in search_roots:
            for tag in root.find_all(["p", "h4", "blockquote"]):
                value = clean_visible_text(tag.get_text("", strip=False))
                if len(value) >= 45 and value not in paragraphs:
                    paragraphs.append(value)

        # Handle text sites whose content is built from nested spans/divs.
        if not paragraphs:
            for root in search_roots:
                for tag in root.find_all(["div", "section"]):
                    # Skip containers that contain other large text containers;
                    # this reduces duplicated concatenated paragraphs.
                    if tag.find(["div", "section"]):
                        continue
                    value = clean_visible_text(tag.get_text("", strip=False))
                    if len(value) >= 70 and value not in paragraphs:
                        paragraphs.append(value)
                    if len(paragraphs) >= 30:
                        break

        if headings:
            st.markdown("#### Headings")
            for heading in headings[:20]:
                st.markdown(f"**{heading}**")

        if paragraphs:
            st.markdown("#### Website text / paragraphs")
            for paragraph in paragraphs[:25]:
                st.write(paragraph)
        else:
            st.info(
                "No readable article paragraphs were found in the page HTML. "
                "The website may load its content dynamically, require a sign-in, "
                "or block automated requests."
            )

        st.markdown("#### 🖼️ Website images")
        if not image_urls:
            st.caption(
                "No image URLs were found in the page HTML. "
                "Some websites load images only after browser interaction."
            )
        else:
            shown = 0
            for image_url in image_urls[:8]:
                try:
                    image_bytes = fetch_public_image(image_url)
                    if image_bytes:
                        st.image(image_bytes, use_container_width=True)
                        shown += 1
                except Exception:
                    continue

            if shown == 0:
                st.caption(
                    f"Found {len(image_urls)} image URL(s), but the image servers "
                    "did not provide publicly accessible image files."
                )
            else:
                st.caption(f"Displayed {shown} accessible image(s).")

    except Exception as error:
        st.warning(f"Website content preview unavailable: {error}")


# =========================================================
# 15. TABS
# =========================================================

text_tab, website_tab, history_tab, info_tab = st.tabs([
    "📝 Text Analysis",
    "🌐 Website Authenticity",
    "🕒 History",
    "📚 Project Information"
])


# =========================================================
# 16. TEXT ANALYSIS TAB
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

    if st.button("🔍 Analyze Text", key="analyze_text"):
        if not user_text.strip():
            st.warning("Please enter some text.")
        else:
            try:
                with st.spinner("Analyzing text..."):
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

                # Generate a local LIME explanation for the RoBERTa result.
                with st.spinner("Generating LIME explanation..."):
                    try:
                        lime_explanation = explain_text_with_lime(
                            user_text,
                            predicted_class
                        )
                        display_lime_explanation(
                            lime_explanation,
                            predicted_class
                        )
                    except Exception as lime_error:
                        st.warning(
                            "RoBERTa prediction completed, but LIME explanation "
                            f"could not be generated: {lime_error}"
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
                    "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Type": "Text",
                    "Input": user_text[:70],
                    "Result": result,
                    "Confidence": f"{confidence * 100:.2f}%"
                })

            except Exception as error:
                st.error(f"Text model error: {error}")


# =========================================================
# 17. WEBSITE AUTHENTICITY TAB
# =========================================================

with website_tab:
    st.header("🌐 Website Authenticity Detection")

    st.write(
        "Enter a website URL. The system analyzes URL "
        "characteristics using a Deep Neural Network "
        "and collects supplementary RDAP/WHOIS and DNS information."
    )

    website_url = st.text_input(
        "Website URL:",
        placeholder="https://example.com"
    )

    if st.button("🔍 Analyze Website", key="analyze_website"):
        if not website_url.strip():
            st.warning("Please enter a website URL.")
        else:
            try:
                clean_url = website_url.strip()

                if not re.match(r"^https?://", clean_url, re.IGNORECASE):
                    clean_url = "https://" + clean_url

                parsed = urlparse(clean_url)
                hostname = parsed.hostname

                if not hostname:
                    st.error("Invalid website URL.")
                    st.stop()

                if parsed.username or parsed.password:
                    st.error(
                        "URLs containing embedded usernames or passwords "
                        "are not supported."
                    )
                    st.stop()

                if parsed.scheme not in ("http", "https"):
                    st.error("Only HTTP and HTTPS URLs are supported.")
                    st.stop()

                # Domain information
                st.success("✅ URL feature extraction completed.")

                official_domain = is_known_official_domain(hostname)

                st.subheader("🌐 Domain Information")

                domain_info = get_domain_information(
                    hostname,
                    clean_url
                )

                for key, value in domain_info.items():
                    st.write(f"**{key}:** {value}")

                # RDAP / WHOIS information
                st.divider()
                st.subheader("🧾 WHOIS Domain Registration Details")

                with st.spinner(
                    "Retrieving domain registration information..."
                ):
                    registration_info = get_domain_registration_info(
                        hostname
                    )

                for key, value in registration_info.items():
                    st.write(f"**{key}:** {value}")

                if registration_info["Lookup status"] != "Successful (RDAP)":
                    st.warning(
                        "Domain registration information could not be "
                        "retrieved. This does not mean the website is malicious."
                    )

                # DNS records
                st.divider()
                st.subheader("🌐 DNS Records")

                with st.spinner("Retrieving DNS records..."):
                    dns_information = get_dns_information(hostname)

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
                            f"**{label}:** " + "; ".join(records[:5])
                        )

                        if len(records) > 5:
                            st.caption(f"+ {len(records) - 5} more")
                    else:
                        st.write(f"**{label}:** No record")

                st.info(
                    "RDAP/WHOIS and DNS are supplementary domain-intelligence "
                    "checks. Missing records or hidden registration details "
                    "do not alone prove that a website is malicious."
                )

                # DNN analysis
                st.divider()
                st.subheader("🧠 Deep Learning Analysis")

                with st.spinner("Analyzing website using DNN..."):
                    features, hostname = extract_domain_features(clean_url)

                    website_model, scaler = load_website_model()

                    scaled_features = scaler.transform(
                        features.reshape(1, -1)
                    )

                    input_tensor = torch.tensor(
                        scaled_features,
                        dtype=torch.float32
                    ).to(DEVICE)

                    with torch.no_grad():
                        output = website_model(input_tensor)
                        fake_probability = torch.sigmoid(output).item()
                        genuine_probability = 1 - fake_probability

                # DNN prediction
                if fake_probability >= 0.5:
                    dnn_prediction = "Suspicious / Fake"
                else:
                    dnn_prediction = "Genuine / Legitimate"

                if official_domain:
                    website_result = "Known Official Domain"
                    website_confidence = genuine_probability
                else:
                    website_result = dnn_prediction
                    website_confidence = (
                        fake_probability
                        if fake_probability >= 0.5
                        else genuine_probability
                    )

                # Final result
                st.divider()
                st.subheader("🎯 Website Authenticity Result")

                if official_domain:
                    st.success("✅ KNOWN OFFICIAL DOMAIN")
                    st.info(
                        "This hostname matches a configured "
                        "OpenAI or ChatGPT official domain."
                    )
                elif dnn_prediction == "Suspicious / Fake":
                    st.error("🔴 SUSPICIOUS / FAKE WEBSITE")
                else:
                    st.success("🟢 GENUINE / LEGITIMATE WEBSITE")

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
                        "Suspicious"
                        if fake_probability >= 0.5
                        else "Genuine"
                    )

                if official_domain:
                    st.caption(
                        "The official-domain match is a separate hostname "
                        "check. The DNN probabilities remain unchanged. "
                        "This match does not guarantee that every page or link is safe."
                    )

                # Risk distribution
                st.divider()
                st.subheader("📊 Website Risk Distribution")

                st.write(
                    f"🟢 Genuine — {genuine_probability * 100:.2f}%"
                )
                st.progress(float(genuine_probability))

                st.write(
                    f"🔴 Fake/Suspicious — {fake_probability * 100:.2f}%"
                )
                st.progress(float(fake_probability))

                # Website content preview
                st.divider()
                st.subheader("📄 Website Content Preview")

                if fake_probability >= 0.5:
                    st.error(
                        "⛔ Content preview blocked: this website was "
                        "classified as suspicious by the DNN. "
                        "Its paragraphs and images will not be loaded."
                    )
                else:
                    st.success(
                        "The website passed the current DNN screening. "
                        "A limited content preview will be displayed below."
                    )
                    display_website_content(clean_url)

                # DNN input features
                st.divider()

                with st.expander("🧠 DNN Input Features"):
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

                    for name, value in zip(feature_names, features):
                        st.write(f"**{name}:** {value}")

                # History
                st.session_state.history.append({
                    "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Type": "Website",
                    "Input": clean_url[:70],
                    "Result": website_result,
                    "Confidence": f"{website_confidence * 100:.2f}%"
                })

            except Exception as error:
                st.error(f"Website analysis error: {error}")


# =========================================================
# 18. HISTORY TAB
# =========================================================

with history_tab:
    st.header("🕒 Analysis History")

    if st.session_state.history:
        for item in reversed(st.session_state.history):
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

            st.caption(f"{item['Time']} | {item['Input']}")
            st.divider()

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No analysis history available.")


# =========================================================
# 19. PROJECT INFORMATION
# =========================================================

with info_tab:
    st.header("📚 Project Information")

    st.subheader("Project Title")
    st.write(
        "Explainable AI-Based Digital Content Authenticity "
        "and Website Trust Assessment Using Deep Learning"
    )

    st.subheader("Models Used")
    st.write("1. RoBERTa — AI-generated text detection.")
    st.write("2. Deep Neural Network — Website authenticity prediction.")

    st.subheader("Explainable AI")
    st.write("LIME provides local explanations by identifying words that influence the RoBERTa text classification prediction.")

    st.subheader("Additional Technologies")
    st.write("• LIME — Local text-prediction explanations.")
    st.write("• RDAP — Domain registration information.")
    st.write("• DNS — Domain record analysis.")
    st.write("• Official-domain matching — Configured domain-name check.")
    st.write("• BeautifulSoup — HTML content extraction.")
    st.write("• Requests — Website retrieval.")
    st.write("• Streamlit — Interactive user interface.")

    st.warning(
        "Website authenticity predictions are probabilistic. "
        "RDAP/WHOIS, DNS and URL features provide signals, "
        "but cannot guarantee that a website is safe or fraudulent. "
        "LIME explanations are local approximations and are not proof of authorship."
    )


# =========================================================
# 20. FOOTER
# =========================================================

st.divider()
st.caption("AI Content & Website Authenticity Detection System")
