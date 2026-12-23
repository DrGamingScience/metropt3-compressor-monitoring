"""Run with python -m streamlit run streamlit_app.py."""
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import dashboard as demo

st.set_page_config(page_title="MetroPT-3 · Giám sát máy nén", page_icon="🚇", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1280px;padding-top:3.3rem}
.hero {background:#102b40;color:#f6fafb;border-radius:15px;padding:1.5rem 2rem;
       border-left:6px solid #24b7a0;margin-bottom:12px}
.hero small {color:#8ce5d3;letter-spacing:2px;font-weight:700}
.hero h1 {color:white;font-size:clamp(22px,3vw,34px);padding:6px 0 4px}
.hero p {margin:0;color:#c7dce6}
[data-testid="stMetric"] {padding:12px 16px;border:1px solid #8da5b74a;border-radius:12px}
[data-testid="stMetricValue"] {font-size:1.55rem}
</style>
<div class="hero"><small>METROPT-3 &nbsp; / &nbsp; PORTO &nbsp; • &nbsp; 2020</small>
<h1>Giám sát máy nén khí</h1>
<p>Phát hiện rò khí trên dữ liệu lịch sử &nbsp; · &nbsp; 7 cảm biến &nbsp; / &nbsp; 4 mô hình &nbsp; / &nbsp; 2 fold</p></div>
""", unsafe_allow_html=True)
with st.expander("Hướng dẫn demo · Bắt đầu tại đây"):
    st.markdown("""
1. **01 · Dữ liệu** — Chọn E04 và cảm biến TP3. Xem vùng vàng, rồi mở bảng đặc trưng để thấy cách 7 kênh tạo ra 35 giá trị mỗi phút.
2. **02 · Fold 1** — Giữ q = 0,90, thử 1/1 rồi 5/10 để so sánh báo giả. Bảng này tra cứu kết quả đã lưu. Quy tắc chuyển sang Fold 2 luôn là 5/10.
3. **03 · Fold 2** — Chọn tập kiểm thử tháng 6–7, giữ cả bốn mô hình và bấm **Chạy dự đoán**. Sau khi có bảng toàn tập, chọn **E04** rồi chuyển giữa ECOD và Isolation Forest để so sánh độ trễ. Thử **E03** để xem thứ tự thay đổi ra sao.
4. **03 · Tháng 8** — Đổi tập đánh giá và chạy lại. Đọc số đợt báo giả trên mỗi ngày hợp lệ.
5. **04 · So sánh** — Đối chiếu F1 với độ trễ và xem đóng góp cảm biến của MAD hoặc Autoencoder trên E04.
""")
data_tab, tune_tab, run_tab, review_tab = st.tabs([
    "01   Dữ liệu", "02   Fold 1 · Chọn cấu hình",
    "03   Fold 2 · Dự đoán", "04   So sánh & giải thích"])
TEAL, BLUE, RED = "#008978", "#3972b7", "#df533e"
EVENTS = ["E01", "E02", "E03", "E04"]


@st.cache_resource(show_spinner="Đang đọc dữ liệu cảm biến…")
def raw(path, modified):
    return demo.read_raw(path)


def chart(fig, height=330):
    fig.update_layout(height=height, margin=dict(l=5, r=10, t=12, b=5),
                      legend=dict(orientation="h", y=-0.2), hovermode="x unified")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def table(frame):
    st.dataframe(frame, hide_index=True, width="stretch")


def saved(filename):
    return pd.read_csv(demo.REPORT / (filename + ".csv"))


def shade(fig, event):
    a, b = demo.event_bounds(event)
    fig.add_vrect(x0=a, x1=b, fillcolor="#f4af48", opacity=.16, line_width=0)


def overview(source):
    info = demo.ROOT / "data/processed/fold2/feature_summary.json"
    if info.exists():
        stats = json.loads(info.read_text(encoding="utf-8"))["cleaning"]
        metrics([("Bản ghi gốc", f"{stats['initial_rows']:,}"),
                 ("Bản ghi đứng", f"{stats['dropped_flatline_records']:,}"),
                 ("Đoạn đứng ≥ 30 phút", stats["dropped_flatline_runs"]),
                 ("Bản ghi sau lọc", f"{stats['cleaned_rows']:,}")])
    left, right = st.columns([1, 2])
    event = left.selectbox("Sự cố tham chiếu", EVENTS, index=3)
    sensor = right.selectbox("Cảm biến", demo.ANALOG_SENSORS, index=1)
    start, end = demo.event_bounds(event)
    pad = pd.Timedelta(hours=6)
    frame = source.iloc[source.timestamp.searchsorted(start-pad):
                        source.timestamp.searchsorted(end+pad, side="right")]
    unit = {"Oil_temperature": "°C", "Motor_current": "A"}.get(sensor, "bar")
    fig = px.line(frame, x="timestamp", y=sensor, color_discrete_sequence=[TEAL],
                  labels={"timestamp": "", sensor: f"{sensor} ({unit})"})
    shade(fig, event)
    chart(fig, 280)
    st.caption("Vùng vàng là khoảng sự cố được ghi nhận. Kéo trên biểu đồ để phóng to.")
    with st.expander("Từ tín hiệu gốc đến 35 đặc trưng"):
        st.write("Mỗi phút lấy mẫu trong [t − 5 phút, t). Cần ít nhất 15 mẫu, khoảng trống tối đa 120 giây, kể cả hai biên. Các đoạn cả 7 kênh đứng từ 30 phút được lọc ngoại tuyến.")
        protocol = "fold1" if event in EVENTS[:2] else "fold2"
        features, _ = demo.extract(source, protocol, start, start+pd.Timedelta(minutes=60))
        st.caption("Các phút hợp lệ đầu sự cố · trung bình, độ lệch chuẩn, min, max và độ dốc mỗi phút.")
        table(features[features.timestamp >= start.isoformat()].head(10))
        table(frame.head(8))


def grid():
    st.subheader("Chọn một quy tắc chung từ 12 cấu hình")
    st.caption("Kết quả đã lưu trên E01 và E02 · 73.482 phút huấn luyện tham chiếu · 15.533 phút hiệu chỉnh · 48.487 phút thẩm định.")
    shared = saved("shared")
    eligible = shared[shared.min_detected == 2]
    best = eligible.sort_values(["mean_f1", "worst_fa", "quantile", "persistence"],
                                ascending=[False, True, False, True]).iloc[0]
    metrics([("Phân vị đã khóa", f"{best['quantile']:.2f}"),
             ("Quy tắc cảnh báo", best.persistence),
             ("F1 trung bình", f"{best.mean_f1:.4f}"),
             ("Báo giả cao nhất / ngày", f"{best.worst_fa:.2f}")])
    st.write("Giữ các cấu hình mà cả bốn mô hình đều phát hiện đủ hai sự cố. Chọn F1 trung bình cao nhất, ưu tiên mức báo giả thấp hơn khi bằng điểm.")
    a, b = st.columns([1, 1.15])
    with a:
        fig = px.bar(shared, x=shared["quantile"].map(lambda v: f"{v:.3f}"),
                     y="mean_f1", color="persistence", barmode="group",
                     color_discrete_sequence=["#99aec2", BLUE, TEAL],
                     labels={"x": "Phân vị", "mean_f1": "F1 trung bình", "persistence": "m/k"})
        fig.update_xaxes(type="category")
        chart(fig, 355)
        st.caption("Không có cấu hình chung nào đạt cả hai mục tiêu 2/2 sự cố và tối đa 5 đợt báo giả/ngày cho mọi mô hình.")
    with b:
        table(shared.drop(columns="all_meet_budget").round(4).rename(columns={
            "quantile":"q", "persistence":"m/k", "mean_f1":"F1 TB",
            "worst_fa":"FA/ngày max", "min_detected":"Sự cố min"}))
    st.markdown("#### Kiểm tra từng mô hình")
    a, b = st.columns(2)
    q = a.selectbox("Phân vị q", sorted(shared["quantile"].unique()))
    rule = b.radio("Số lần vượt trong cửa sổ", ["1/1", "3/5", "5/10"], index=2, horizontal=True)
    runs = saved("grid")
    selected = runs[(runs["quantile"] == q) & (runs.persistence == rule)
                    & runs.seed.isin(["fixed", "42"])].copy()
    selected["detector"] = selected.detector.map(demo.NAMES)
    table(selected[["detector", "threshold", "precision", "recall", "f1",
                    "false_alarm_episodes_per_day", "incidents_detected"]].round(4).rename(columns={
        "detector":"Mô hình", "threshold":"Ngưỡng", "false_alarm_episodes_per_day":"FA/ngày",
        "incidents_detected":"Sự cố"}))
    st.caption("Thao tác này chỉ tra cứu Fold 1. Tab dự đoán luôn giữ q = 0,90 và 5/10.")


def replay(path):
    st.subheader("Dự đoán trên toàn bộ tập đánh giá")
    st.write("Lần đầu demo, giữ cả bốn mô hình và chọn **Fold 2**. Nhấn **Chạy dự đoán**, sau đó mở E04 để so sánh thời điểm cảnh báo.")
    datasets = {"fold2": "Fold 2 · Kiểm thử tháng 6–7", demo.AUG: "Tháng 8 · Kiểm tra báo giả"}
    a, b = st.columns([1, 1.35])
    protocol = a.selectbox("Tập đánh giá", list(datasets), format_func=datasets.get, key="dataset")
    names = b.multiselect("Mô hình", list(demo.NAMES), default=list(demo.NAMES),
                          format_func=demo.NAMES.get)
    start, end = map(pd.Timestamp, demo.BOUNDS[protocol])
    st.caption(f"{start:%d/%m %H:%M} — {end:%d/%m %H:%M}   ·   q = 0,90   ·   5/10   ·   seed 42 cho IF và AE")
    with st.expander("Chương trình tính gì khi chạy?"):
        st.write("Ứng dụng đọc CSV gốc, lọc đoạn cảm biến đứng ngoại tuyến và tính 35 đặc trưng mỗi phút. "
                 "Các mô hình đã học lại trên 118.854 phút tham chiếu của Fold 2. Mỗi ngưỡng lấy từ 13.378 điểm hiệu chỉnh riêng của mô hình. Tháng 8 dùng lại mô hình và ngưỡng này.")
        st.write("Hệ thống cảnh báo khi phút hiện tại vượt ngưỡng và có ít nhất 5 lần vượt trong tối đa 10 phút hợp lệ liên tiếp gần nhất. Nhãn sự cố chỉ dùng để đối chiếu kết quả.")
    if not names:
        st.info("Chọn ít nhất một mô hình.")
    signature = (protocol, tuple(names))
    if st.button("Chạy dự đoán", type="primary", disabled=not names):
        st.session_state.pop("run", None)
        with st.spinner("Đang tính đặc trưng, chấm điểm và đối chiếu toàn tập…"):
            result = demo.predict(raw(path, path.stat().st_mtime_ns), protocol, start, end, names)
            summary = demo.evaluate_run(result)
            csv = result.to_csv(index=False).encode("utf-8-sig")
            st.session_state.run = signature, result, summary, csv
            st.session_state.pop("zoom", None)
    if "run" not in st.session_state or st.session_state.run[0] != signature:
        return
    _, result, summary, csv = st.session_state.run
    n = result.timestamp.nunique()
    valid = int(result.is_valid.sum() / len(names))
    st.markdown("#### Kết quả toàn tập")
    metrics([("Phút hợp lệ", f"{valid:,} / {n:,}"), ("Độ phủ", f"{valid/n:.1%}"),
             ("Mô hình đã chạy", len(names))])
    table(summary.round(4))
    if protocol == demo.AUG:
        st.caption("Tháng 8 không có sự cố được ghi nhận. Hãy so sánh số đợt báo giả và FA/ngày thay cho các chỉ số cần mẫu dương.")
    else:
        st.caption("E03 và E04 ghi độ trễ từ đầu sự cố đến cảnh báo đầu tiên trong sự cố. F1 và AP tính theo phút. FA/ngày là số đợt báo giả trên mỗi 1.440 phút hợp lệ.")
    with st.expander("Cách đọc kết quả"):
        st.markdown("""
- **Precision** cho biết trong các phút cảnh báo, bao nhiêu phần thuộc sự cố. **Recall** cho biết tỷ lệ phút sự cố được cảnh báo.
- **F1** kết hợp Precision và Recall. **AP** đánh giá khả năng xếp các phút sự cố lên trước theo điểm bất thường qua nhiều ngưỡng.
- **Sự cố** đếm số sự cố có ít nhất một cảnh báo. Một mô hình có thể đạt F1 cao nhưng phát hiện muộn một sự cố ngắn.
- **FA/ngày** đếm các đợt cảnh báo liên tiếp không giao với sự cố, chia cho số ngày dữ liệu hợp lệ. Thấp hơn nghĩa là ít đợt báo giả hơn.
""")
    st.markdown("#### Xem chi tiết trên biểu đồ")
    st.caption("Đổi mô hình hoặc phóng to để xem lại kết quả vừa chạy. Bảng và CSV luôn bao gồm toàn tập.")
    label = st.radio("Mô hình hiển thị", result.model.unique().tolist(), horizontal=True, key="chart_model")
    use_log = (
        st.checkbox("Hiển thị trục Y theo thang logarit (Autoencoder)", value=True, key="ae_log_y")
        if label == "Autoencoder" else False
    )
    options = ["Toàn tập", "Chọn khoảng ngày"]
    if protocol == "fold2":
        options[1:1] = ["E03", "E04"]
    zoom = st.radio("Phạm vi biểu đồ", options, horizontal=True, key="zoom")
    lo, hi = start, end
    if zoom in EVENTS:
        onset, finish = demo.event_bounds(zoom)
        lo, hi = onset - pd.Timedelta(hours=6), finish + pd.Timedelta(hours=6)
        st.caption(f"{zoom} · {onset:%d/%m %H:%M} — {finish:%d/%m %H:%M} · Hiển thị thêm 6 giờ trước và sau sự cố.")
    elif zoom == "Chọn khoảng ngày":
        dates = st.date_input("Khoảng hiển thị", (start.date(), end.date()),
                              min_value=start.date(), max_value=end.date(),
                              key=f"dates_{protocol}", format="DD/MM/YYYY")
        if len(dates) == 2:
            lo = pd.Timestamp(dates[0])
            hi = min(end, pd.Timestamp(dates[1]) + pd.Timedelta(hours=23, minutes=59))
        else:
            st.info("Chọn thêm ngày kết thúc để thu hẹp biểu đồ.")
    frame = result[(result.model == label) & result.timestamp.between(lo, hi)]
    hits = frame[frame.alert]
    threshold_val = float(frame.threshold.iloc[0])
    plot_scores = frame["score"]
    plot_hits = hits
    dropped_non_pos = 0
    apply_log = False
    if use_log and threshold_val > 0:
        non_pos = plot_scores.notna() & (plot_scores <= 0)
        dropped_non_pos = int(non_pos.sum())
        plot_scores = plot_scores.where(~non_pos)
        plot_hits = hits[hits["score"] > 0]
        apply_log = bool(plot_scores.notna().any())
    fig = go.Figure()
    fig.add_scattergl(x=frame.timestamp, y=plot_scores, name="Điểm bất thường",
                      line=dict(color=BLUE, width=1.5), connectgaps=False)
    fig.add_scattergl(x=plot_hits.timestamp, y=plot_hits.score, name="Cảnh báo", mode="markers",
                      marker=dict(color=RED, size=5))
    fig.add_hline(y=threshold_val, line_dash="dash", line_color=TEAL,
                  annotation_text="Ngưỡng")
    for key in frame.event_id.dropna().unique():
        if key in EVENTS:
            a, b = demo.event_bounds(key)
            fig.add_vrect(x0=max(lo, a), x1=min(hi, b), fillcolor="#f4af48", opacity=.16, line_width=0)
    fig.update_xaxes(range=[lo, hi])
    if apply_log:
        fig.update_yaxes(type="log")
    chart(fig)
    if dropped_non_pos:
        st.caption(f"Đã ẩn {dropped_non_pos} phút có điểm ≤ 0 trên trục log (không ảnh hưởng bảng chỉ số và CSV).")
    st.caption("Vàng · sự cố đã ghi nhận. Đỏ · cảnh báo. Khoảng đứt · thiếu dữ liệu hợp lệ. Kéo chuột để phóng to, nhấp đúp để đặt lại.")
    st.download_button("Tải CSV dự đoán toàn tập", csv,
                       f"metropt-{start:%Y%m%d}-{end:%Y%m%d}.csv", "text/csv")


def compare():
    st.subheader("Kết quả thực nghiệm đã lưu")
    st.caption("Fold 1 dùng để chọn cấu hình. Fold 2 là đánh giá hồi cứu. Hai tập có sự cố và thời lượng khác nhau.")
    runs = pd.concat([saved("validation").assign(Fold="Fold 1"),
                      saved("fold2_test").assign(Fold="Fold 2")], ignore_index=True)
    runs["Mô hình"] = runs.detector.map(demo.NAMES)
    base = runs[runs.seed.isin(["42", "fixed"])].copy()
    options = {"F1":"f1", "AP":"ap", "Precision":"precision", "Recall":"recall",
               "Đợt báo giả / ngày":"false_alarm_episodes_per_day"}
    metric = st.radio("Chỉ số", list(options), horizontal=True)
    chart(px.bar(base, x="Mô hình", y=options[metric], color="Fold", barmode="group",
                 text_auto=".3f", labels={options[metric]:metric},
                 color_discrete_sequence=[BLUE, TEAL]), 270)
    st.write("Isolation Forest có F1 cao nhất ở seed 42 nhưng báo E04 sau 146 phút. ECOD báo sau 6 phút. Cần kiểm chứng trên nhiều sự cố hơn trước khi triển khai.")
    with st.expander("Độ ổn định theo seed và báo giả tháng 8"):
        table(runs.loc[runs.seed != "fixed", ["Fold", "Mô hình", "seed", "f1", "ap",
              "false_alarm_episodes_per_day"]].round(4).rename(columns={"false_alarm_episodes_per_day":"FA/ngày"}))
        st.caption("Bảng tĩnh từ báo cáo · Độ ổn định theo seed trên Fold 2 (seed 7 và 123; seed 42 nằm ở bảng trên). Isolation Forest bỏ sót E04 ở seed 123.")
        table(pd.DataFrame(SEEDS, columns=["Mô hình", "Seed", "F1", "FA/ngày", "Sự cố"]))
        st.caption("Bảng tĩnh từ báo cáo · Báo giả tháng 8 trên 36.450 phút hợp lệ, không có sự cố được ghi nhận (có thể tính lại từ CSV gốc ở Tab 03).")
        table(pd.DataFrame({"Mô hình": list(demo.NAMES.values()), "Số đợt báo giả":[110,8,7,61],
                            "FA/ngày":[4.35,0.32,0.28,2.41]}))
    st.markdown("#### Cảm biến nào thay đổi trong sự cố?")
    a, b = st.columns(2)
    event = a.selectbox("Sự cố", EVENTS, index=3)
    name = b.selectbox("Phân tích đóng góp", ["MAD", "Autoencoder"])
    summary = demo.ROOT / "docs/demo" / event / "summary.json"
    attr = pd.DataFrame(json.loads(summary.read_text(encoding="utf-8"))["attribution"])
    attr = attr[attr.model.str.startswith(name)].rename(columns={
        "baseline":"Trước sự cố", "incident":"Trong sự cố", "sensor":"Cảm biến"})
    fig = px.bar(attr, x="Cảm biến", y=["Trước sự cố","Trong sự cố"], barmode="group",
                 color_discrete_sequence=[BLUE, RED], labels={"value":"Đóng góp trung bình", "variable":""})
    chart(fig, 290)
    st.caption(f"{event} · So với 360 phút hợp lệ gần nhất trước sự cố. Đây là đóng góp vào điểm MAD hoặc sai số tái tạo AE, chưa xác định nguyên nhân vật lý.")


SEEDS = [("Autoencoder", 7, .627, 5.64, "2/2"), ("Autoencoder", 123, .292, 6.72, "2/2"),
         ("Isolation Forest", 7, .758, 1.23, "2/2"), ("Isolation Forest", 123, .934, .38, "1/2")]
path = demo.raw_path()
with data_tab:
    if path.exists():
        overview(raw(path, path.stat().st_mtime_ns))
    else:
        st.warning("Thiếu CSV MetroPT-3. Xem hướng dẫn cài đặt trong README. Các bảng kết quả đã lưu vẫn dùng được.")
    st.markdown("#### Phân chia theo thời gian · 2020")
    table(pd.DataFrame([
        ["Fold 1", "01/02 – 31/03", "01/04 – 14/04", "15/04 – 31/05", "E01, E02 · Thẩm định"],
        ["Fold 2", "01/02 – 14/05", "15/05 – 28/05", "01/06 – 31/07", "E03, E04 · Kiểm thử"],
        ["Tháng 8", "Dùng lại Fold 2", "Dùng lại Fold 2", "01/08 – 04:00 01/09", "Kiểm tra báo giả"]
    ], columns=["Giai đoạn","Huấn luyện","Hiệu chỉnh","Đánh giá","Mục tiêu"]))
    st.caption("Fold 2 loại các cửa sổ huấn luyện chạm sự cố. Chỉ quy tắc q và m/k được chuyển từ Fold 1.")
with tune_tab:
    grid()
with run_tab:
    try:
        replay(path)
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(f"Không thể chạy dự đoán. {exc}")
        st.caption("Kiểm tra CSV, các gói mô hình và phiên bản PyTorch theo hướng dẫn trong README.")
with review_tab:
    compare()
