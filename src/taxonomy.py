"""
Complaint taxonomy for fintech app reviews.

Built from manual reading of 55 negative reviews (see notebooks/01_eda.ipynb).
This file is the single source of truth: the LLM prompt and the
DistilBERT label set are both generated from it.
"""

TOPICS = {
    "onboarding_verification": "Problems signing up or verifying identity as a NEW user: "
        "KYC checks, ID/document uploads rejected, verification codes during registration, "
        "account opening delays.",
    "login_access": "EXISTING users cannot log in: forgotten passwords, OTP/2FA codes not "
        "arriving, new phone or device not accepted.",
    "account_restriction": "Account limited, frozen, suspended or closed; funds held "
        "(e.g. 180-day holds); appeals rejected.",
    "payments_transfers": "Transfers or payments that fail, are delayed or do not arrive; "
        "refunds; adding money / top-ups; withdrawals to bank.",
    "fees_charges": "Complaints or praise about fees, commissions, exchange rates, "
        "ATM charges, subscription costs or hidden charges.",
    "fraud_security": "Unauthorized transactions, scams, hacked accounts, suspicious "
        "activity, security concerns.",
    "app_bugs_performance": "App crashes, freezes, is slow, too large, or features "
        "technically do not work.",
    "ui_ux": "Design and usability: confusing navigation, hard to find features, "
        "unwanted redesigns, too many ads.",
    "customer_support": "The MAIN complaint is about customer service: no response, "
        "unhelpful agents, bots, long waits.",
    "general_other": "General opinion with no specific topic (e.g. 'great app', "
        "'worst company ever') or a topic not covered above.",
}

LABELING_RULES = """
- Assign exactly ONE primary topic per review.
- If several issues are mentioned, choose the ROOT CAUSE of the problem.
  Example: "My transfer failed and support did not help" -> payments_transfers.
- Use customer_support only when support itself is the main complaint.
- Positive reviews also get a topic (e.g. "cheap transfers!" -> fees_charges).
"""

TOPIC_NAMES = list(TOPICS.keys())