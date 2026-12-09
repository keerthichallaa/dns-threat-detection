"""Explains detections: Claude LLM if an API key exists, otherwise rule-based text."""
import os

from dotenv import load_dotenv

load_dotenv()


def rule_based_explanation(domain, prob, f) -> str:
    reasons = []
    if f["entropy"] > 3.5:
        reasons.append("the domain name looks random (high entropy), typical of DGA malware")
    if f["suspicious_tld"]:
        reasons.append("it uses a TLD frequently abused by attackers")
    if f["nxdomain_ratio"] > 0.25:
        reasons.append("many lookups fail (high NXDOMAIN ratio)")
    if f["query_rate"] > 40:
        reasons.append("the query rate is unusually high")
    if f["txt_ratio"] > 0.1:
        reasons.append("there are many TXT queries, a sign of possible DNS tunneling")
    if f["avg_ttl"] < 300:
        reasons.append("the TTL is very low, common in fast-flux networks")
    if not reasons:
        reasons.append("no strong suspicious indicators were found")
    verdict = "SUSPICIOUS" if prob >= 0.5 else "NORMAL"
    return (
        f"**Verdict:** {verdict} ({prob:.0%} threat probability)\n\n"
        f"**Why:** For `{domain}`, " + "; ".join(reasons) + ".\n\n"
        "**Recommendations:**\n"
        "1. Check the domain on VirusTotal or a threat-intel feed.\n"
        "2. Block it at the DNS firewall if confirmed malicious.\n"
        "3. Isolate the device that made the queries and run an antivirus scan."
    )


def explain(domain, prob, f, api_key: str = "") -> str:
    api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key or api_key == "your_api_key_here":
        return rule_based_explanation(domain, prob, f)
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        prompt = f"""You are a SOC analyst assistant. An ML model analysed this DNS activity.

Domain: {domain}
Threat probability: {prob:.2f}
Features: {f}

In simple language (max 150 words) give:
1. Verdict
2. Why it may be suspicious (or safe), based on the features
3. Three short security recommendations"""
        msg = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text
    except Exception as e:
        return rule_based_explanation(domain, prob, f) + f"\n\n_(LLM unavailable: {e})_"
