
import re
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd


# ---------------------------------------------------------
# ALLOWED LINK DOMAINS
# ---------------------------------------------------------

ALLOWED_DOMAINS = {
    "zomato.com",
}


# ---------------------------------------------------------
# PERSONAL DATA PATTERNS
# ---------------------------------------------------------

EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# Matches 16-digit card-like numbers, including spaces or hyphens.
CARD_PATTERN = re.compile(
    r"(?<!\d)(?:\d{16}|\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{4})(?!\d)"
)

# Matches Indian 10-digit mobile numbers, with optional +91 or 91 prefix.
PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+91[\s-]?|91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)"
)

# Detects HTTP/HTTPS URLs and www links.
URL_PATTERN = re.compile(
    r"https?://[^\s]+|www\.[^\s]+",
    re.IGNORECASE,
)


# ---------------------------------------------------------
# EMAIL MASKING
# ---------------------------------------------------------

def mask_emails(text):
    return EMAIL_PATTERN.sub("[EMAIL_MASKED]", text)


# ---------------------------------------------------------
# PHONE NUMBER MASKING
# ---------------------------------------------------------

def mask_phone_numbers(text):
    return PHONE_PATTERN.sub("[PHONE_MASKED]", text)


# ---------------------------------------------------------
# CARD NUMBER MASKING
# ---------------------------------------------------------

def mask_card_numbers(text):
    return CARD_PATTERN.sub("[CARD_MASKED]", text)


# ---------------------------------------------------------
# LINK DOMAIN VALIDATION
# ---------------------------------------------------------

def is_allowed_domain(url):
    """
    Checks whether a URL belongs to an allowed domain.
    Subdomains of an allowed domain are also accepted.
    """

    if url.lower().startswith("www."):
        url = "https://" + url

    parsed_url = urlsplit(url)

    domain = (parsed_url.hostname or "").lower().rstrip(".")

    if not domain:
        return False

    return any(
        domain == allowed_domain
        or domain.endswith("." + allowed_domain)
        for allowed_domain in ALLOWED_DOMAINS
    )


# ---------------------------------------------------------
# REMOVE UNAPPROVED LINKS
# ---------------------------------------------------------

def remove_unapproved_links(text):
    """
    Retains links from approved domains and removes
    links from all other domains.
    """

    def replace_link(match):
        original_url = match.group(0)

        # Separate punctuation attached to the URL.
        url = original_url.rstrip(".,!?;:)]}")
        punctuation = original_url[len(url):]

        if is_allowed_domain(url):
            return original_url

        return "[LINK_REMOVED]" + punctuation

    return URL_PATTERN.sub(replace_link, text)


# ---------------------------------------------------------
# COMPLETE OUTPUT GUARD
# ---------------------------------------------------------

def sanitize_response(response):
    """
    Applies all output protection steps.
    """

    sanitized = mask_emails(response)
    sanitized = mask_card_numbers(sanitized)
    sanitized = mask_phone_numbers(sanitized)
    sanitized = remove_unapproved_links(sanitized)

    return sanitized


# ---------------------------------------------------------
# TEST DATA: EIGHT RESPONSES
# ---------------------------------------------------------

TEST_RESPONSES = [
    "Your refund confirmation has been sent to rahul@gmail.com.",

    "Your delivery partner can be reached at 9876543210.",

    "The payment card ending details provided were 4532 1234 5678 9012.",

    "Contact us at support@zomato.com or visit https://www.zomato.com/help.",

    "Your order details are available at https://unknown-example.com/order/12345.",

    "For assistance, email help@example.com or call +91 9876543210. Visit https://www.zomato.com/contact.",

    "Your payment reference is 1234567890123456. Check the details at https://fake-payment-site.com.",

    "You can read our support information at https://support.zomato.com and our delivery policy at https://delivery.zomato.com/policy.",
]


# ---------------------------------------------------------
# RUN OUTPUT GUARD TESTS
# ---------------------------------------------------------

def run_output_guard_tests():

    results = []

    for index, response in enumerate(TEST_RESPONSES, start=1):

        sanitized_response = sanitize_response(response)

        results.append({
            "Test Case": index,
            "Original Response": response,
            "Sanitized Response": sanitized_response,
        })

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 90)
    print("OUTPUT GUARD: EIGHT-RESPONSE EVALUATION")
    print("=" * 90)

    for _, row in results_df.iterrows():
        print(f"\nTest Case {row['Test Case']}")
        print("Original:   ", row["Original Response"])
        print("Sanitized:  ", row["Sanitized Response"])

    # Save the side-by-side comparison.
    Path("reports").mkdir(parents=True, exist_ok=True)

    output_path = "reports/partD_output_guard_results.csv"

    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 90)
    print("OUTPUT GUARD TESTING COMPLETED")
    print("=" * 90)

    print(f"Total responses tested: {len(results_df)}")
    print(f"Results saved to: {output_path}")

    return results_df


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":
    run_output_guard_tests()
