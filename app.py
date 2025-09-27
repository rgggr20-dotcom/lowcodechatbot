import os, json, time, uuid
import requests
import streamlit as st

st.set_page_config(page_title="Lapor Kerusakan Publik", page_icon="🗿")
st.title("Chatbot Lapor Kerusakan")

AGENCY_MAP = {
    "jalan_berlubang":  {"nama": "Dinas Bina Marga / PU",          "kontak": "bina-marga@pemda.go.id"},
    "lampu_jalan_mati": {"nama": "Dinas Perhubungan (PJU)",         "kontak": "dishub@pemda.go.id"},
    "rambu_rusak":      {"nama": "Dinas Perhubungan (Lalu Lintas)", "kontak": "dishub@pemda.go.id"},
    "sampah_menumpuk":  {"nama": "DLH / Dinas Kebersihan",          "kontak": "dlh@pemda.go.id"},
    "tidak_tahu":       {"nama": "Pusat Layanan Publik",            "kontak": "contact-center@pemda.go.id"},
}
CATEGORIES = list(AGENCY_MAP.keys())

OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct")
HF_TOKEN     = st.secrets.get("HF_API_TOKEN", None)
HF_MODEL_ID  = st.secrets.get("HF_MODEL_ID", "mistralai/Mistral-7B-Instruct-v0.3")

DEBUG = st.sidebar.toggle("Debug mode", value=False)

SYSTEM = """Kamu adalah asisten pelapor kerusakan publik di Indonesia
Tugas kamu: dari teks laporan singkat, tentukan ini:
-kategori: salah satu dari ["jalan_berlubang","lampu_jalan_mati","rambu_rusak","sampah_menumpuk","tidak_tahu"]
-jalan: nama jalan/gang bila ada (string atau null)
-kota: kota/kabupaten bila ada (string atau null)
-provinsi: provinsi bila ada (string atau null)
-confidence: angka 0.0..1.0 keyakinan kategori
-rationale: ringkas 1-2 kalimat

Kembalikan hanya JSON murni dengan kunci persis seperti di atas
Jika ragu kategori, pakai "tidak_tahu"
Jangan menambah teks lain di luar JSON
"""

def user_prompt(text: str) -> str:
  return f"Teks: {text}\n\nBalas dalam JSON (tanpa markdown):"

def call_ollama(model: str, prompt: str) -> str | None:
  try:
    resp = requests.post(f"{OLLAMA_URL}/api/generate", json={
      "model": model,
      "prompt": f"[SYSTEM]\n{SYSTEM}\n\n[USER]\n{prompt}\n\n[ASSISTANT]\n",
      "stream": False,
      "options": {"temperature": 0.2, "num_ctx": 4096}
    }, timeout=60)
    resp.raise_for_status()
    return resp.json().get("response","").strip()
  except Exception as e:
    if DEBUG: st.sidebar.write({"ollama_error": str(e)})
    return None

def call_hf_inference(model_id: str, prompt: str) -> str | None:
  if not HF_TOKEN: return None
  try:
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    payload = {
      "inputs": f"[SYSTEM]\n{SYSTEM}\n\n[USER]\n{prompt}\n\n[ASSISTANT]\n",
      "parameters": {"max_new_tokens": 300, "temperature": 0.2}
    }
    r = requests.post(f"https://api-inference.huggingface.co/models/{model_id}",
                      headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()
    # format HF bervariasi: list dengan generated_text, atau single dict
    if isinstance(data, list) and data and "generated_text" in data[0]:
      out = data[0]["generated_text"]
      # ambil bagian terakhir setelah [ASSISTANT]
      return out.split("[ASSISTANT]")[-1].strip()
    if isinstance(data, dict) and isinstance(data.get("generated_text"), str):
      return data["generated_text"].split("[ASSISTANT]")[-1].strip()
    return None
  except Exception as e:
    if DEBUG: st.sidebar.write({"hf_error": str(e)})
    return None
    
def llm_json(text: str) -> dict | None:
  prompt = user_prompt(text)
  raw = call_ollama(OLLAMA_MODEL, prompt)
  if raw is None:
    raw = call_hf_inference(HF_MODEL_ID, prompt)
  if raw is None:
    return None
  raw = raw.strip().strip("`").strip()
  try:
    if raw.count("{")>=1 and raw.count("}")>=1:
      raw = raw[raw.find("{"): raw.rfind("}")+1]
    data = json.loads(raw)
    return data
  except Exception as e:
    if DEBUG: st.sidebar.write({"json_parse_error": str(e), "raw": raw[:500]})
    return None

def llm_json(text: str) -> dict | None:
  prompt = user_prompt(text)
  raw = call_ollama(OLLAMA_MODEL, prompt)
  if raw is None:
    raw = call_hf_inference(HF_MODEL_ID, prompt)
  if raw is None:
    return None
  # kadang LLM mengirim code fence; bersihkan
  raw = raw.strip().strip("`").strip()
  # cari blok JSON pertama
  try:
    # kalau ada JSON dalam teks panjang, coba potong di '{' pertama ke '}' terakhir
    if raw.count("{")>=1 and raw.count("}")>=1:
      raw = raw[raw.find("{"): raw.rfind("}")+1]
    data = json.loads(raw)
    return data
  except Exception as e:
    if DEBUG: st.sidebar.write({"json_parse_error": str(e), "raw": raw[:500]})
    return None

def ticket_id():
  return "TCK-" + time.strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper()

def agency_from(cat: str):
  return AGENCY_MAP.get(cat, AGENCY_MAP["tidak_tahu"])

def loc_line(d: dict | None):
  if not d: return "(lokasi belum terdeteksi)"
  street = d.get("street") or None
  city   = d.get("city") or None
  prov   = d.get("province") or None
  parts=[]
  if street: parts.append(f"Jalan/Gang: {street}")
  if city:   parts.append(f"Kota/Kab: {city}")
  if prov:   parts.append(f"Provinsi: {prov}")
  return " | ".join(parts) if parts else "(lokasi belum terdeteksi)"

def normalize_yesno(s: str) -> str:
  #prompt untuk konfirmasi kirim sekarang
  s = (s or "").strip().lower()
  yes = {"y","ya","yes","ok","oke","kirim","send","iya","yup","lanjut"}
  no  = {"n","no","tidak","jangan","batal","cancel","nggak","ga","gak"}
  if s in yes: return "yes"
  if s in no:  return "no"
  return ""

if "messages" not in st.session_state: st.session_state.messages = []
if "pending"  not in st.session_state: st.session_state.pending  = None  # dict hasil LLM + teks asli

for role, content in st.session_state.messages:
  with st.chat_message(role):
    st.write(content)

user_text = st.chat_input("Tulis laporan Anda (boleh singkat):")
if user_text:
  st.session_state.messages.append(("user", user_text))
  with st.chat_message("user"): st.write(user_text)

  # Jika sedang menunggu konfirmasi -> baca jawaban y/n atau klarifikasi
  if st.session_state.pending:
    ans = normalize_yesno(user_text)
    if ans == "yes":
      p = st.session_state.pending
      tujuan = agency_from(p["category"])
      t = ticket_id()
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
      # ini klarifikasi -> gabungkan dengan teks sebelumnya agar LLM punya konteks
      merged = (st.session_state.pending.get("_raw_text","") + ". " + user_text).strip()
      data = llm_json(merged)
      if not data:
        st.session_state.messages.append(("assistant","Maaf, saya belum bisa memahami. Bisa dijelaskan lagi?"))
        with st.chat_message("assistant"): st.write("Maaf, saya belum bisa memahami. Bisa dijelaskan lagi?")
      else:
        cat = data.get("category","tidak_tahu")
        if cat not in CATEGORIES: cat = "tidak_tahu"
        conf = float(data.get("confidence", 0.5) or 0.5)
        st.session_state.pending = {
          "_raw_text": merged,
          "kategori": cat,
          "jalan": data.get("jalan"),
          "kota": data.get("kota"),
          "provinsi": data.get("provinsi"),
          "confidence": conf,
          "rationale": data.get("rationale","")
        }
        tujuan = agency_from(cat)
        reply = (
          f"Kategori: **{cat}** (conf {conf:.2f})\n"
          f"Lokasi: {loc_line(data)}\n"
          f"Instansi: {tujuan['nama']} ({tujuan['kontak']})\n\n"
          f"Kirim sekarang? (y/n)"
        )
        st.session_state.messages.append(("assistant", reply))
        with st.chat_message("assistant"): st.write(reply)
  else:
    # permintaan baru -> panggil LLM sekali
    data = llm_json(user_text)
    if not data:
      st.session_state.messages.append(("assistant","Maaf, model tidak merespon. Pastikan Ollama jalan atau isi HF_API_TOKEN."))
      with st.chat_message("assistant"): st.write("Maaf, model tidak merespon. Pastikan Ollama jalan atau isi HF_API_TOKEN.")
    else:
      cat = data.get("category","tidak_tahu")
      if cat not in CATEGORIES: cat = "tidak_tahu"
      conf = float(data.get("confidence", 0.5) or 0.5)
      st.session_state.pending = {
        "_raw_text": user_text,
        "category": cat,
        "street": data.get("street"),
        "city": data.get("city"),
        "province": data.get("province"),
        "confidence": conf,
        "rationale": data.get("rationale","")
      }
      tujuan = agency_from(cat)
      reply = (
        f"Kategori: **{cat}** (conf {conf:.2f})\n"
        f"Lokasi: {loc_line(data)}\n"
            f"Instansi: {tujuan['nama']} ({tujuan['kontak']})\n\n"
            f"Kirim sekarang? (y/n)"
        )
      st.session_state.messages.append(("assistant", reply))
      with st.chat_message("assistant"): st.write(reply)
          
if DEBUG:
    st.sidebar.markdown("### Diagnostics")
    st.sidebar.write({
        "OLLAMA_URL": OLLAMA_URL,
        "OLLAMA_MODEL": OLLAMA_MODEL,
        "HF_MODEL_ID": HF_MODEL_ID,
        "HF_TOKEN?": bool(HF_TOKEN),
        "pending": st.session_state.pending
    })
