import os, json, time, uuid, re
import requests
import streamlit as st

st.set_page_config(page_title="Lapor Kerusakan Publik", page_icon="🛠️")
st.title("🛠️ Chatbot Lapor Kerusakan (HF Space Only)")

AGENCY_MAP = {
    "jalan_berlubang":  {"nama": "Dinas Bina Marga / PU",          "kontak": "bina-marga@pemda.go.id"},
    "lampu_jalan_mati": {"nama": "Dinas Perhubungan (PJU)",         "kontak": "dishub@pemda.go.id"},
    "rambu_rusak":      {"nama": "Dinas Perhubungan (Lalu Lintas)", "kontak": "dishub@pemda.go.id"},
    "sampah_menumpuk":  {"nama": "DLH / Dinas Kebersihan",          "kontak": "dlh@pemda.go.id"},
    "tidak_tahu":       {"nama": "Pusat Layanan Publik",            "kontak": "contact-center@pemda.go.id"},
}
CATEGORIES = set(AGENCY_MAP.keys())

SPACE_URL = st.secrets.get("HF_SPACE_URL", "").strip()  # ex: https://username-space.hf.space
DEBUG = st.sidebar.toggle("Debug mode", value=False)

SYSTEM = (
    "Kamu adalah asisten pelapor kerusakan publik di Indonesia.\n"
    "Dari teks laporan singkat, kembalikan HANYA JSON murni dengan kunci persis:\n"
    '{\n'
    '  "category": "jalan_berlubang" | "lampu_jalan_mati" | "rambu_rusak" | "sampah_menumpuk" | "tidak_tahu",\n'
    '  "street": string|null,\n'
    '  "city": string|null,\n'
    '  "province": string|null,\n'
    '  "confidence": float (0.0..1.0),\n'
    '  "rationale": string (1-2 kalimat ringkas)\n'
    '}\n'
    "Jika ragu kategori, gunakan \"tidak_tahu\". Jangan keluarkan teks di luar JSON."
)

def user_prompt(text: str) -> str:
    return f"Teks: {text}\n\nBalas HANYA JSON (tanpa markdown):"

def ticket_id() -> str:
    return "TCK-" + time.strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper()

def agency_from(cat: str):
    return AGENCY_MAP.get(cat, AGENCY_MAP["tidak_tahu"])

def loc_line(d: dict | None) -> str:
    if not d: return "(lokasi belum terdeteksi)"
    parts=[]
    if d.get("street"):   parts.append(f"Jalan/Gang: {d['street']}")
    if d.get("city"):     parts.append(f"Kota/Kab: {d['city']}")
    if d.get("province"): parts.append(f"Provinsi: {d['province']}")
    return " | ".join(parts) if parts else "(lokasi belum terdeteksi)"

def normalize_yesno(s: str) -> str:
    s = (s or "").strip().lower()
    if s in {"y","ya","yes","ok","oke","kirim","send","iya","yup","lanjut"}: return "yes"
    if s in {"n","no","tidak","jangan","batal","cancel","nggak","ga","gak"}:  return "no"
    return ""

def _extract_json_block(text: str) -> str | None:
    s = (text or "").strip().strip("`").strip()
    if s.count("{") and s.count("}"):
        s = s[s.find("{"): s.rfind("}")+1]
    m = re.search(r"\{[\s\S]*\}", s)
    return m.group(0) if m else None

def call_hf_space(prompt: str) -> str | None:
    if not SPACE_URL: return None
    body = {
        "inputs": f"[SYSTEM]\n{SYSTEM}\n\n[USER]\n{prompt}\n\n[ASSISTANT]\n",
        "parameters": {"max_new_tokens": 320, "temperature": 0.15}
    }
    try:
        url = SPACE_URL.rstrip("/") + "/generate"
        r = requests.post(url, json=body, timeout=90)
        if r.status_code == 404:
            url2 = SPACE_URL.rstrip("/") + "/v1/chat/completions"
            alt = {
                "model": "space-model",
                "messages": [{"role":"system","content":SYSTEM},{"role":"user","content":prompt}],
                "temperature": 0.15, "max_tokens": 320
            }
            r2 = requests.post(url2, json=alt, timeout=90)
            if r2.ok:
                data = r2.json()
                return data["choices"][0]["message"]["content"].strip()
            r3 = requests.post(SPACE_URL, json={"data":[body["inputs"]]}, timeout=90)
            if r3.ok:
                data = r3.json()
                if isinstance(data, dict):
                    out = data.get("data", [""])[0]
                    return str(out).strip()
            return None
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict):
            out = data.get("generated_text") or data.get("text")
            if out: return out.strip()
        if isinstance(data, list) and data and isinstance(data[0], dict):
            out = data[0].get("generated_text") or data[0].get("text")
            if out: return out.strip()
        return r.text.strip()
    except Exception as e:
        if DEBUG: st.sidebar.write({"hf_space_error": str(e)})
        return None

def infer_json(text: str) -> dict | None:
    raw = call_hf_space(user_prompt(text))
    if not raw: return None
    jb = _extract_json_block(raw) or raw
    try:
        data = json.loads(jb)
    except Exception:
        if DEBUG: st.sidebar.write({"space_json_error":"parse fail","raw": raw[:400]})
        return None
    # normalisasi + validasi minimal
    cat = data.get("category")
    if cat not in CATEGORIES:
        data["category"] = "tidak_tahu"
    try:
        data["confidence"] = float(data.get("confidence", 0.5))
    except Exception:
        data["confidence"] = 0.5
    for k in ("street","city","province","rationale"):
        if k in data and isinstance(data[k], str) and not data[k].strip():
            data[k] = None if k != "rationale" else ""
    return data

# ===== State =====
if "messages" not in st.session_state: st.session_state.messages = []
if "pending"  not in st.session_state: st.session_state.pending  = None  # dict hasil LLM + teks asli

for role, content in st.session_state.messages:
    with st.chat_message(role): st.write(content)

user_text = st.chat_input("Tulis laporan Anda (boleh singkat):")
if user_text:
    st.session_state.messages.append(("user", user_text))
    with st.chat_message("user"): st.write(user_text)

    if st.session_state.pending:
        ans = normalize_yesno(user_text)
        if ans == "yes":
            p = st.session_state.pending
            tujuan = agency_from(p["category"]); t = ticket_id()
            sent = (
                f"📨 Terkirim!\n"
                f"• Nomor tiket : {t}\n"
                f"• Tujuan      : {tujuan['nama']} ({tujuan['kontak']})\n"
                f"• Ringkasan   : {p['category']} (conf {p['confidence']:.2f}) | {loc_line(p)}"
            )
            st.session_state.messages.append(("assistant", sent))
            with st.chat_message("assistant"): st.write(sent)
            st.session_state.pending = None
        elif ans == "no":
            st.session_state.pending = None
            st.session_state.messages.append(("assistant","Dibatalkan. Silakan kirim ulang dengan perbaikan."))
            with st.chat_message("assistant"): st.write("Dibatalkan. Silakan kirim ulang dengan perbaikan.")
        else:
            merged = (st.session_state.pending.get("_raw_text","") + ". " + user_text).strip()
            data = infer_json(merged)
            if not data:
                msg = "Maaf, saya belum bisa memahami. Tolong lengkapi kategori/jalan/kota/provinsi."
                st.session_state.messages.append(("assistant", msg))
                with st.chat_message("assistant"): st.write(msg)
            else:
                st.session_state.pending = {"_raw_text": merged, **data}
                tujuan = agency_from(data["category"])
                reply = (
                    f"Kategori: **{data['category']}** (conf {data['confidence']:.2f})\n"
                    f"Lokasi: {loc_line(data)}\n"
                    f"Instansi: {tujuan['nama']} ({tujuan['kontak']})\n\n"
                    f"Kirim sekarang? (y/n)"
                )
                st.session_state.messages.append(("assistant", reply))
                with st.chat_message("assistant"): st.write(reply)
    else:
        data = infer_json(user_text)
        if not data:
            msg = (
                "Model belum merespons/JSON tidak valid. Pastikan **HF_SPACE_URL** benar dan Space sedang *Running*.\n"
                "Atau tuliskan ulang dengan menyertakan kategori/jalan/kota/provinsi."
            )
            st.session_state.messages.append(("assistant", msg))
            with st.chat_message("assistant"): st.write(msg)
        else:
            st.session_state.pending = {"_raw_text": user_text, **data}
            tujuan = agency_from(data["category"])
            reply = (
                f"Kategori: **{data['category']}** (conf {data['confidence']:.2f})\n"
                f"Lokasi: {loc_line(data)}\n"
                f"Instansi: {tujuan['nama']} ({tujuan['kontak']})\n\n"
                f"Kirim sekarang? (y/n)"
            )
            st.session_state.messages.append(("assistant", reply))
            with st.chat_message("assistant"): st.write(reply)

# ===== Debug =====
if DEBUG:
    st.sidebar.markdown("### Diagnostics")
    st.sidebar.write({
        "SPACE_URL": SPACE_URL,
        "pending": st.session_state.pending
    })
    if st.sidebar.button("Self-test"):
        sample = "Ada jalan berlubang di Jalan Melati, Kota Bandung, Provinsi Jawa Barat"
        out = infer_json(sample)
        st.sidebar.write({"self_test": out})
