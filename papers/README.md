# Tài liệu thuật toán

Mỗi mục dẫn tới bài báo và phần cần đọc khi triển khai. Quy ước dataset, thời gian và benchmark của nhóm nằm trong [đặc tả dự án](../docs/project-spec.md). Có thể lưu PDF đọc ngoại tuyến trong `papers/local/`.

## MAD · Linh · #4

Leys, Ley, Klein, Bernard và Licata (2013). *Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median*. Đọc phần định nghĩa median absolute deviation và cách diễn giải độ lệch so với median. [DOI](https://doi.org/10.1016/j.jesp.2013.03.013) · [Bản tác giả tại Đại học Luxembourg](https://orbilu.uni.lu/bitstream/10993/59204/1/Leys_MAD_final-libre.pdf)

Áp dụng cho dự án bằng cách tính median và MAD từng feature trên train tham chiếu. #4 ghi rõ hệ số chuẩn hóa nếu dùng, cách xử lý MAD bằng 0 và quy tắc gộp độ lệch thành một score. Kiểm chứng với ví dụ có cột hằng. [issue #4](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/4)

## Isolation Forest · Khải · #5

Liu, Ting và Zhou (2008). *Isolation Forest*. Đọc phần tạo cây cô lập, độ dài đường đi và cách quy đổi thành điểm. [DOI](https://doi.org/10.1109/ICDM.2008.17) · [PDF trên trang tác giả tại Đại học Nam Kinh](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf)

Nhóm dùng scikit-learn với một cấu hình và seed cố định. Dùng `-score_samples(X)` để thống nhất chiều điểm cao là bất thường. Benchmark hiệu chỉnh ngưỡng từ bảng score. [Tài liệu `score_samples`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html#sklearn.ensemble.IsolationForest.score_samples) · [issue #5](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/5)

## ECOD · Long · #6

Li, Zhao, Hu, Botta, Ionescu và Chen (2022). *ECOD: Unsupervised Outlier Detection Using Empirical Cumulative Distribution Functions*. Đọc phần xác suất đuôi trái, đuôi phải và công thức gộp đóng góp qua các chiều. [DOI](https://doi.org/10.1109/TKDE.2022.3159580) · [Bản arXiv v3](https://arxiv.org/abs/2201.00382v3) · [PDF](https://arxiv.org/pdf/2201.00382v3)

Bản dùng trong dự án giữ cố định phân phối tham chiếu từ train khi chấm dữ liệu mới. #6 ghi quy tắc cho giá trị trùng, sàn xác suất và thứ tự gộp điểm. Kiểm chứng cùng một hàng giữ nguyên score khi chấm riêng hoặc cùng batch. [issue #6](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/6)

## Autoencoder · Hiếu · #7

Alhammadi, Zaiter và Jaradat (2025). *An Autoencoder-Based Framework for Time-Series Anomaly Detection in Metro Train Air Production Units*. Đọc phần biểu diễn dữ liệu đầu vào, huấn luyện tái tạo và dùng sai số tái tạo để chấm bất thường. [Bài báo IEEE](https://doi.org/10.1109/GCAIoT68269.2025.11275546)

Nhóm thử một Autoencoder nhận và tái tạo cùng vector đặc trưng. Fit scaler và model trên train tham chiếu. Dùng sai số tái tạo bình phương trung bình của mỗi hàng làm score. Kích thước đầu vào, dữ liệu và cách đặt ngưỡng theo đặc tả của nhóm. [issue #7](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/7)
