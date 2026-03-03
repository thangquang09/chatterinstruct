import streamlit as st
import json
import random
import csv
import os
from pathlib import Path

BASE_DIR = Path("/mnt/speech/nhandt23/06_thang")
MODELS = {
    "Chatterbox": BASE_DIR / "instruct-tts-chatterbox" / "benchmark" / "instructttseval_en.jsonl",
    "VoxInstruct": BASE_DIR / "VoxInstruct" / "benchmark" / "instructttseval_en.jsonl",
    "ParlerTTS": BASE_DIR / "parler-tts" / "benchmark" / "instructttseval_en.jsonl",
}
INSTRUCTION_TYPES = ["APS", "DSD", "RP"]
SEED = 42
NUM_SAMPLES = 10
MOS_DIR = BASE_DIR / "instruct-tts-chatterbox" / "mos"
RESULTS_DIR = MOS_DIR / "results"
USER_CSV_PATH = MOS_DIR / "user.csv"
INSTRUCTIONS_CSV_PATH = MOS_DIR / "instructions_for_translation.csv"
MOS_LABELS = {1: "1 - Bad", 2: "2 - Poor", 3: "3 - Fair", 4: "4 - Good", 5: "5 - Excellent"}
SCORE_Q_KEY = "score_q"
SCORE_I_KEY = "score_i"
FIELDNAMES = ["id", "instruction_type", "sample_label", "model", SCORE_Q_KEY, SCORE_I_KEY]


def _user_csv_path(user_id):
    return RESULTS_DIR / f"{user_id}.csv"


def load_users():
    users = {}
    if not USER_CSV_PATH.exists():
        return users
    with open(USER_CSV_PATH, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            users[row["userID"]] = row["username"]
    return users


def register_user(username, existing_users):
    """Append user mới vào user.csv, trả về userID mới."""
    if existing_users:
        next_id = max(int(uid) for uid in existing_users.keys()) + 1
    else:
        next_id = 0
    USER_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not USER_CSV_PATH.exists() or USER_CSV_PATH.stat().st_size == 0
    with open(USER_CSV_PATH, "a", newline="", encoding="utf-8") as f:
        if write_header:
            f.write("userID,username\n")
        f.write(f"{next_id},{username}\n")
    return str(next_id)


def load_instructions_vi():
    out = {}
    if not INSTRUCTIONS_CSV_PATH.exists():
        return out
    with open(INSTRUCTIONS_CSV_PATH, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="|"):
            out[(row["id"].strip(), row["tasktype"].strip())] = (row.get("instruction_vi") or "").strip()
    return out


@st.cache_data
def load_all_data():
    model_data = {}
    for model_name, jsonl_path in MODELS.items():
        entries = {}
        with open(jsonl_path, "r") as f:
            for line in f:
                entry = json.loads(line.strip())
                entries[entry["id"]] = entry
        model_data[model_name] = entries

    common_ids = set.intersection(*(set(d.keys()) for d in model_data.values()))
    common_ids = sorted(common_ids, key=lambda x: int(x.split("_")[1]))

    rng = random.Random(SEED)
    sampled_ids = rng.sample(common_ids, NUM_SAMPLES)

    eval_items = []
    for sid in sampled_ids:
        for itype in INSTRUCTION_TYPES:
            eval_items.append({"id": sid, "instruction_type": itype})

    return model_data, eval_items


def get_shuffled_models(item_id, instruction_type, evaluator_id):
    rng = random.Random(f"{item_id}_{instruction_type}_{evaluator_id}")
    models = list(MODELS.keys())
    rng.shuffle(models)
    return models


def load_existing_results(user_id):
    """Đọc file CSV riêng của user → dict {(id, itype, model): (score_q, score_i)}."""
    ratings = {}
    path = _user_csv_path(user_id)
    if not path.exists():
        return ratings
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["id"], row["instruction_type"], row["model"])
            sq = int(row[SCORE_Q_KEY]) if row.get(SCORE_Q_KEY) else None
            si = int(row[SCORE_I_KEY]) if row.get(SCORE_I_KEY) else None
            ratings[key] = (sq, si)
    return ratings


def save_results(user_id, ratings, eval_items):
    """Ghi file CSV riêng cho user. Không ảnh hưởng file của user khác."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = _user_csv_path(user_id)
    tmp_path = path.with_suffix(".csv.tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for item in eval_items:
            shuffled = get_shuffled_models(item["id"], item["instruction_type"], user_id)
            for label_idx, model_name in enumerate(shuffled):
                key = (item["id"], item["instruction_type"], model_name)
                val = ratings.get(key)
                if not val:
                    continue
                sq, si = val if isinstance(val, tuple) else (None, val)
                if sq is None and si is None:
                    continue
                writer.writerow({
                    "id": item["id"],
                    "instruction_type": item["instruction_type"],
                    "sample_label": chr(65 + label_idx),
                    "model": model_name,
                    SCORE_Q_KEY: sq if sq is not None else "",
                    SCORE_I_KEY: si if si is not None else "",
                })
    os.replace(str(tmp_path), str(path))


def main():
    st.set_page_config(page_title="MOS Evaluation", layout="wide")
    st.title("MOS Evaluation - Blind Test")

    model_data, eval_items = load_all_data()
    users = load_users()

    PLACEHOLDER = "__none__"

    # Nếu vừa đăng ký xong, set default cho selectbox trước khi render
    if "_registered_uid" in st.session_state:
        st.session_state["selected_uid"] = st.session_state.pop("_registered_uid")

    uid_list = [PLACEHOLDER] + list(users.keys())
    label_map = {PLACEHOLDER: "-- Chọn tên của bạn --"}
    label_map.update({uid: f"{uname} (ID: {uid})" for uid, uname in users.items()})

    st.sidebar.subheader("Chọn tên của bạn")
    selected_uid = st.sidebar.selectbox(
        "Người đánh giá",
        options=uid_list,
        format_func=lambda uid: label_map[uid],
        key="selected_uid",
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Chưa có tên? Đăng ký mới")
    new_name = st.sidebar.text_input("Nhập họ tên của bạn", key="new_user_name")
    if st.sidebar.button("Đăng ký", key="register_btn"):
        name_stripped = new_name.strip()
        if not name_stripped:
            st.sidebar.error("Vui lòng nhập tên.")
        elif name_stripped in users.values():
            st.sidebar.error(f"Tên **{name_stripped}** đã tồn tại. Hãy chọn từ danh sách ở trên.")
        else:
            new_uid = register_user(name_stripped, users)
            st.session_state["_registered_uid"] = new_uid
            st.rerun()

    if selected_uid == PLACEHOLDER:
        st.info("Vui lòng **chọn tên của bạn** ở thanh bên trái để bắt đầu đánh giá. Nếu chưa có tên, hãy đăng ký mới.")
        return

    evaluator_id = selected_uid
    evaluator_display = users[selected_uid]
    st.sidebar.write(f"Xin chào, **{evaluator_display}**!")

    if "loaded_evaluator" not in st.session_state or st.session_state.loaded_evaluator != evaluator_id:
        st.session_state.ratings = load_existing_results(evaluator_id)
        st.session_state.loaded_evaluator = evaluator_id
        st.session_state.current_idx = 0
    if "current_idx" not in st.session_state:
        st.session_state.current_idx = 0

    total = len(eval_items)
    completed = 0
    ratings_full = 0
    for item in eval_items:
        shuffled = get_shuffled_models(item["id"], item["instruction_type"], evaluator_id)
        page_ok = True
        for m in shuffled:
            val = st.session_state.ratings.get((item["id"], item["instruction_type"], m))
            if not val or val[0] is None or val[1] is None:
                page_ok = False
            else:
                ratings_full += 1
        if page_ok:
            completed += 1

    st.sidebar.markdown("---")
    st.sidebar.subheader("Progress")
    st.sidebar.progress(completed / total)
    st.sidebar.write(f"**{completed} / {total}** pages completed")
    st.sidebar.write(f"**{ratings_full} / {total * 3}** samples with Q-MOS + I-MOS")

    st.sidebar.markdown("---")

    idx = st.session_state.current_idx
    item = eval_items[idx]
    sid = item["id"]
    itype = item["instruction_type"]

    shuffled_models = get_shuffled_models(sid, itype, evaluator_id)

    text = model_data[shuffled_models[0]][sid]["text"]
    instruction = model_data[shuffled_models[0]][sid][itype]["instruction"]
    instructions_vi = load_instructions_vi()
    instruction_vi = instructions_vi.get((sid, itype), "") or "(chưa dịch)"

    st.markdown(f"### Evaluation {idx + 1} / {total}")
    st.markdown(f"**ID:** `{sid}` &nbsp; | &nbsp; **Instruction Type:** `{itype}`")

    with st.expander("Text to synthesize (văn bản cần đọc)", expanded=True):
        st.write(text)

    with st.expander("Instruction (VI)", expanded=True):
        st.write(instruction_vi)

    show_en = st.checkbox("Show EN", value=False, key="show_instruction_en")
    if show_en:
        with st.expander("Instruction (EN)", expanded=True):
            st.write(instruction)

    st.markdown("---")
    st.markdown("**Hai thang điểm (1–5: Bad → Excellent):**")
    st.markdown(
        "- **Q-MOS (Quality):** Chất lượng âm thanh và độ tự nhiên của giọng nói (naturalness, clarity, không lỗi kỹ thuật)."
    )
    st.markdown(
        "- **I-MOS (Instruction):** Độ tuân theo chỉ dẫn — giọng nói có đúng với mô tả trong instruction (pitch, speed, emotion, tone, ...) hay không."
    )

    cols = st.columns(3)
    for col_idx, (col, model_name) in enumerate(zip(cols, shuffled_models)):
        label = chr(65 + col_idx)
        audio_path = model_data[model_name][sid][itype]["gen_path"]
        rating_key = (sid, itype, model_name)

        val = st.session_state.ratings.get(rating_key)
        if isinstance(val, tuple):
            current_q, current_i = val
        else:
            current_q, current_i = None, val

        with col:
            st.markdown(f"#### Sample {label}")
            if os.path.exists(audio_path):
                st.audio(audio_path, format="audio/wav")
            else:
                st.error(f"Audio not found: {audio_path}")

            options = list(MOS_LABELS.values())

            q_idx = options.index(MOS_LABELS[current_q]) if current_q else None
            score_q = st.radio(
                "**Q-MOS** (chất lượng / độ tự nhiên)",
                options=options,
                index=q_idx,
                key=f"q_{sid}_{itype}_{label}",
                horizontal=False,
            )
            i_idx = options.index(MOS_LABELS[current_i]) if current_i else None
            score_i = st.radio(
                "**I-MOS** (tuân theo chỉ dẫn)",
                options=options,
                index=i_idx,
                key=f"i_{sid}_{itype}_{label}",
                horizontal=False,
            )
            q_val = int(score_q[0]) if score_q else None
            i_val = int(score_i[0]) if score_i else None
            st.session_state.ratings[rating_key] = (q_val, i_val)

    st.markdown("---")

    def _go_prev():
        new_idx = max(0, st.session_state.current_idx - 1)
        st.session_state.current_idx = new_idx
        st.session_state._page_nav = new_idx + 1

    def _go_next():
        new_idx = min(total - 1, st.session_state.current_idx + 1)
        st.session_state.current_idx = new_idx
        st.session_state._page_nav = new_idx + 1

    def _go_to_page():
        st.session_state.current_idx = st.session_state._page_nav - 1

    nav_cols = st.columns([1, 1, 1, 3, 1])

    with nav_cols[0]:
        st.button("Previous", disabled=(idx == 0), use_container_width=True, on_click=_go_prev)

    with nav_cols[1]:
        st.button("Next", disabled=(idx == total - 1), use_container_width=True, on_click=_go_next)

    with nav_cols[2]:
        if st.button("💾 Lưu CSV", use_container_width=True, type="primary"):
            save_results(evaluator_id, st.session_state.ratings, eval_items)
            st.toast("Đã lưu vào CSV.", icon="💾")
        st.caption("Nhớ nhấn **Lưu CSV** trước khi thoát.")

    with nav_cols[4]:
        st.number_input(
            "Go to page", min_value=1, max_value=total, value=idx + 1,
            step=1, label_visibility="collapsed", key="_page_nav", on_change=_go_to_page
        )

    if completed == total:
        st.success("Đã chấm xong. Nhớ nhấn **Lưu CSV** bên trên trước khi thoát.")
        save_results(evaluator_id, st.session_state.ratings, eval_items)


if __name__ == "__main__":
    main()
