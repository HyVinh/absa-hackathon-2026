from itertools import product
from pathlib import Path
import random

PAIRS = [
    [
        ("{p} nhìn ra vịnh, đẹp mê.", "PH:K", "Nhìn từ bể bơi ra vịnh thì đẹp mê.", "TN:K"),
        ("Tầm nhìn từ {p} thoáng và đẹp.", "PH:K", "Quanh khách sạn cảnh thoáng và đẹp.", "VT:K"),
        ("View {p} hướng núi, đẹp quá.", "PH:K", "View từ sân chung hướng núi, đẹp quá.", "TN:K"),
        ("Khách sạn nhìn ra biển đẹp thật.", "NONE", "{p} nhìn ra biển đẹp thật.", "PH:K"),
        ("View đẹp, nhìn rõ cả dòng sông.", "NONE", "Bờ sông quanh khách sạn đẹp, đi bộ thích.", "VT:K"),
    ],
    [
        ("{p} sạch và không có mùi.", "SS:K", "{p} rộng và thoáng.", "PH:K"),
        ("Khăn trong {p} dính vết bẩn.", "SS:C", "Khăn trong {p} đã sờn rách.", "PH:C"),
        ("Nước hồ bơi rất sạch.", "SS:K", "Hồ bơi đủ rộng, bơi thích.", "TN:K"),
        ("Phòng tắm sạch, không bám cặn.", "SS:K", "Phòng tắm rộng, bố trí hợp lý.", "PH:K"),
        ("Gối ở {p} có mùi ẩm.", "SS:C", "Gối ở {p} cứng quá.", "PH:C"),
    ],
    [
        ("{p} yên tĩnh, mình ngủ rất ngon.", "PH:K", "Đường quanh chỗ ở rất yên tĩnh.", "VT:K"),
        ("Ngoài đường tiếng còi hơi ồn.", "VT:C", "Ngoài đường tiếng còi hơi ồn làm mình mất ngủ.", "VT:C PH:C"),
        ("Bên cạnh có công trường ồn.", "VT:C", "{p} cách âm kém, nghe công trường bên cạnh ồn.", "VT:C PH:C"),
        ("Tiếng nói ở hành lang làm mình khó ngủ.", "PH:C", "Tiếng nhạc từ quán bên ngoài nghe rất ồn.", "VT:C"),
        ("Ngõ này khá yên, quanh đây ít xe.", "VT:K", "{p} yên, không nghe tiếng từ phòng kế.", "PH:K"),
    ],
    [
        ("Quầy bar của khách sạn đóng sớm quá.", "AU:C", "Hồ bơi của khách sạn đóng sớm quá.", "TN:C"),
        ("Khu ăn sáng khá chật.", "AU:C", "Khu chờ ở sảnh khá chật.", "TN:C"),
        ("Cà phê chào khách rất thơm.", "AU:K", "Sảnh chờ có chỗ ngồi rất dễ chịu.", "TN:K"),
        ("Nhà hàng của khách sạn trang trí đẹp.", "AU:K", "Khuôn viên của khách sạn trang trí đẹp.", "TN:K"),
        ("Nên có thêm nước uống chào khách.", "AU:C", "Nên có thêm chỗ đỗ xe.", "TN:C"),
    ],
    [
        ("Cả khách sạn trông đẹp ghê.", "NONE", "Cả sảnh trông đẹp ghê.", "TN:K"),
        ("Khách sạn trông sang thật.", "NONE", "{p} trông sang thật.", "PH:K"),
        ("Ấn tượng chung là khách sạn nhìn mới.", "NONE", "Ấn tượng của mình là thang máy nhìn mới và chạy êm.", "TN:K"),
        ("Chỗ nghỉ này nhìn chung rất tuyệt.", "NONE", "Nhân viên ở chỗ nghỉ này rất nhiệt tình.", "NV:K"),
        ("Tổng thể nơi này chưa như mong đợi.", "NONE", "Bữa sáng chưa như mong đợi.", "AU:C"),
    ],
    [
        ("Cơ sở vật chất khu chung xuống cấp.", "TN:C", "Nội thất trong {p} xuống cấp.", "PH:C"),
        ("Cây trong khuôn viên được bố trí đẹp.", "TN:K", "Cây trên đường quanh khách sạn nhìn rất đẹp.", "VT:K"),
        ("Sảnh hơi chật.", "TN:C", "{p} hơi chật.", "PH:C"),
        ("Tiện ích dùng chung hoạt động tốt.", "TN:K", "Thiết bị trong {p} hoạt động tốt.", "PH:K"),
        ("Bàn ghế ở sảnh còn mới và đẹp.", "TN:K", "Bàn ghế bên trong {p} còn mới và đẹp.", "PH:K"),
    ],
    [
        ("Dịch vụ ở đây rất chu đáo.", "NV:K", "Tiện ích ở đây rất đầy đủ.", "TN:K"),
        ("Bố trí phòng cho nhóm quá chậm.", "NV:C", "Cửa phòng đóng mở rất khó.", "PH:C"),
        ("Giờ trả phòng sớm quá.", "NV:C", "Hồ bơi đóng quá sớm.", "TN:C"),
        ("Báo hỏng điều hòa mà lễ tân xử lý rất nhanh.", "NV:K PH:C", "Điều hòa trong {p} chạy tốt và mát.", "PH:K"),
        ("Lễ tân giải thích hóa đơn rất rõ.", "NV:K", "Khoản phí phát sinh quá cao.", "GT:C"),
    ],
    [
        ("Bãi biển bên cạnh đẹp và dễ tới.", "VT:K", "Hồ bơi của khách sạn đẹp và dễ tới.", "TN:K"),
        ("Quán cơm gần chỗ ở bán đồ ăn ngon, rất tiện.", "VT:K", "Nhà hàng của khách sạn bán đồ ăn ngon.", "AU:K"),
        ("Bãi biển gần đó đầy rác.", "VT:C", "Sàn {p} đầy rác.", "SS:C"),
        ("Đường đi ra bãi tắm hơi khó đi.", "VT:C", "Lối đi trong khuôn viên hơi khó đi.", "TN:C"),
        ("Tiệm giặt quanh chỗ ở tiện thật.", "VT:K", "Khách sạn có dịch vụ giặt ủi rất tiện.", "TN:K"),
    ],
    [
        ("Khách sạn có xe đạp cho mượn miễn phí.", "TN:N", "Xe đạp cho mượn đạp nhẹ, tiện đi lại.", "TN:K"),
        ("Có xe đưa đón miễn phí.", "TN:N", "Gói xe đưa đón phụ thu đắt quá.", "TN:N GT:C"),
        ("Bãi đỗ xe rộng và dễ đỗ.", "TN:K", "Bãi đỗ xe thu phí cao quá.", "TN:N GT:C"),
        ("Xe điện chờ khách ngay cổng, rất tiện.", "TN:K", "Ra bến xe chỉ vài bước, rất tiện.", "VT:K"),
        ("Mình thấy gói lưu trú rất đáng tiền.", "GT:K", "Có xe cho khách mượn, mình chưa đi.", "TN:N"),
    ],
    [
        ("Ấm siêu tốc trong {p} bị hỏng.", "PH:C", "Ấm siêu tốc trong {p} đóng đầy cặn bẩn.", "SS:C"),
        ("Tivi trong {p} xem rõ và tiện.", "PH:K", "Tivi trong {p} bám bụi dày.", "SS:C"),
        ("Máy lạnh làm mát nhanh.", "PH:K", "Máy lạnh thổi ra mùi mốc.", "SS:C"),
        ("Khăn tắm sạch và thơm.", "SS:K", "Khăn tắm dày và mềm.", "PH:K"),
        ("Máy sấy tóc chạy yếu.", "PH:C", "Máy sấy tóc có mảng bẩn.", "SS:C"),
    ],
    [
        ("Bữa sáng ăn tạm được.", "AU:C", "Bữa sáng ngon và hợp khẩu vị.", "AU:K"),
        ("Dịch vụ cũng được, chưa thật sự tốt.", "NV:C", "Dịch vụ chu đáo và nhanh.", "NV:K"),
        ("Hồ bơi bình thường thôi.", "TN:C", "Hồ bơi rộng, bơi rất thích.", "TN:K"),
        ("{p} vừa đủ dùng, nhưng thấy hơi chật.", "PH:C", "{p} rộng hơn mình mong đợi.", "PH:K"),
        ("Đồ ăn ít món nhưng nêm ngon.", "AU:KC", "Đồ ăn nhiều món và nêm ngon.", "AU:K"),
    ],
    [
        ("Chỗ từng ở lần trước có giường cứng, còn ở đây giường êm.", "PH:K", "{p} ở đây có giường cứng.", "PH:C"),
        ("Mình lỡ làm đổ cà phê lên chiếc khăn đang dùng.", "NONE", "Nhận khăn có sẵn vệt cà phê khô.", "SS:C"),
        ("Quán đối diện có đồ ăn ngon.", "VT:K", "Nhà hàng khách sạn có đồ ăn ngon.", "AU:K"),
        ("Lễ tân chỗ cũ không nhiệt tình, ở đây thì nhiệt tình.", "NV:K", "Lễ tân khách sạn này không nhiệt tình.", "NV:C"),
        ("Mình tự đánh rơi đồ trên chuyến đi.", "NONE", "Báo mất đồ nhưng nhân viên làm ngơ.", "NV:C"),
    ],
    [
        ("Mình chưa dùng hồ bơi, ở đây có hồ bơi.", "TN:N", "Hồ bơi có khu nước nông rất tiện.", "TN:K"),
        ("Có bàn làm việc trong {p}.", "PH:N", "Bàn làm việc trong {p} quá nhỏ.", "PH:C"),
        ("Bữa sáng phục vụ kiểu tự chọn.", "AU:N", "Bữa sáng tự chọn ít món quá.", "AU:C"),
        ("Mình không có gì để chê về cách phục vụ.", "NV:N", "Mình chê cách phục vụ vì phải chờ lâu.", "NV:C"),
        ("{p} có cửa sổ nhìn ra đồi.", "PH:N", "Cửa sổ {p} nhìn ra đồi rất đẹp.", "PH:K"),
    ],
    [
        ("Giá như vậy mà ở được chỗ này thì quá hời.", "GT:K", "Giá như vậy mà ở chỗ này thì quá đắt.", "GT:C"),
        ("Nhân ziên nhiệt tình nhưng xếp fòng sai.", "NV:KC", "Nhân ziên nhiệt tình và xếp fòng nhanh.", "NV:K"),
        ("Phòg rộng nhg máy lạnh k mát.", "PH:KC", "Phòg rộng và máy lạnh mát nhanh.", "PH:K"),
        ("Ăn sáng ít món mà ngon nha.", "AU:KC", "Ăn sáng ít món mà còn nhạt.", "AU:C"),
        ("Vị trí dễ đi, mà đường vô có tiếng xe ồn.", "VT:KC", "Vị trí dễ đi, đường vô cũng yên.", "VT:K"),
    ],
]
CONTEXT = [
    ("Mình ghi lại vài điều về chuyến này.", "phòng mình"),
    ("Mình ở đây trong chuyến đi ngắn.", "phòng của tụi mình"),
    ("Mình tới vào một buổi chiều.", "căn phòng"),
    ("Mình đi chuyến này cùng gia đình.", "phòng mình đặt"),
    ("Đây là ghi chú của mình sau khi rời đi.", "phòng đã nhận"),
    ("Mình ghé nơi này dịp cuối tuần.", "phòng mình ở"),
]
VOICE = ["", "theo cảm nhận của mình", "riêng mình thấy vậy", "mình ghi nhận thế",
         "đó là cảm nhận của mình", "mình nghĩ thế"]


def variant(text, context, voice, mode):
    if mode == 0:
        return f"{context} {text}" + (f" {voice.capitalize()}." if voice else "")
    if mode == 1:
        return f"{text} {context}" + (f" {voice.capitalize()}." if voice else "")
    return f"{context.rstrip('.')} — {text.rstrip('.')}!" + (f" ({voice})" if voice else "")


def main():
    rng = random.Random(42)
    dest = Path("data/sua_nhan/doi_chung_raw.txt")
    with dest.open("w", encoding="utf-8") as out:
        out.write("# nhóm|id cặp|câu|nhãn. Mẫu câu tự đặt, xem code/tao_doi_chung_quy_uoc.py\n")
        for number, pairs in enumerate(PAIRS, 1):
            options = list(product(range(len(CONTEXT)), VOICE, range(3)))
            for pattern, (a, ya, b, yb) in enumerate(pairs):
                for i, (ctx, voice, mode) in enumerate(rng.sample(options, 30), pattern * 30 + 1):
                    context, room = CONTEXT[ctx]
                    for text, label in ((a, ya), (b, yb)):
                        out.write(f"B{number:02d}|B{number:02d}_{i:03d}|"
                                  f"{variant(text.format(p=room), context, voice, mode)}|{label}\n")


if __name__ == "__main__":
    main()
