"""Reproducible serialization of explicitly authored semantic judgments.
The labels below were individually selected by interpreting original query, code-switched
query and document. Code ONLY serializes/checks labels, NOT rule-based classification.
No independent human judgments are asserted or invented.
"""
from pathlib import Path
import csv, json, collections
SRC=Path('/mnt/data/Phase3_Research_Validation/05_review')
OUT=Path('/mnt/data/G3_AI_Review_Deliverable')
# index | relevance label {0,1,2,U} | individual semantic rationale
A='''
1|1|Trình bày các bộ phận của bộ ly hợp, chưa xác định ly hợp thuộc vị trí/bộ phận nào của xe.
2|2|Trực tiếp mô tả thời tiết Thái Lan tháng 12, độ ẩm và nhiệt độ.
3|2|Nêu nhiệm vụ kỹ sư điện trong phát triển sản phẩm và kiểm thử.
4|1|Nêu nghiên cứu trên chuột về acid acetic và mỡ, chưa chứng minh kết luận hiệu quả ở người.
5|2|Liệt kê các dấu hiệu tiền mãn kinh/menopause điển hình.
6|2|Nêu 4 năm học nha khoa và lộ trình đào tạo liên quan.
7|2|Xác định tuyến tụy là nơi tạo và tiết insulin.
8|2|Giải thích phân biệt đối xử ở cấp tổ chức kèm ví dụ.
9|2|Cung cấp số người thiệt mạng trong vụ Columbine và phân biệt người gây án.
10|2|Giải thích hormone steroid khuếch tán qua màng và điều kiện khuếch tán.
11|2|Nêu khoảng 275 kcal cho khoai tây nướng cỡ lớn.
12|0|Các mức lương được trích dẫn thuộc New Hampshire/Maine, không phải Massachusetts.
13|1|Liệt kê các loại cây cán bột rolling pin; câu hỏi pin không xác định loại pin.
14|1|Chỉ nói Emily Kinney giống diễn viên Harry Potter; không trả lời trực tiếp cô có đóng phim không.
15|1|Có thời tiết một ngày cụ thể năm 2018, không xác minh được yêu cầu thời tiết 'today' tại thời điểm hỏi.
16|2|Định nghĩa vaginal discharge và giải thích chức năng sinh lý.
17|2|Nêu cựu cầu thủ NFL Aaron Hernandez qua đời.
18|2|Giải thích MPV là mean platelet volume trong xét nghiệm máu.
19|0|Đưa chiều rộng cầu thang/độ cao đầu người và bậc, không có chiều cao tay vịn.
20|2|Nêu các nguyên nhân tử vong hàng đầu thế giới ở giai đoạn lịch sử đã nêu.
21|2|Nêu cây sồi là loài tạo quả acorn.
22|2|Neptune xa Mặt Trời hơn Saturn và có nhiệt độ rất thấp, đủ suy ra so sánh.
23|1|Tư vấn đón em bé và vai trò anh chị lớn, không làm rõ đối tượng/kiểu phản ứng được hỏi.
24|2|Nêu công dụng của milk thistle, nhất là hỗ trợ gan.
25|2|Đưa học phí Ranger College theo năm và đối tượng cư trú.
26|1|Chỉ nêu cơ quan tiểu bang quản lý chương trình trợ cấp cựu quân nhân UCX, không bao quát luật chung.
27|2|Nêu nhiệt độ trung bình tháng/năm ở Clearwater.
28|0|Định nghĩa 'signed' chung, không phải định nghĩa theo quy định Idaho.
29|0|Mô tả Tết Việt Nam nhưng không cung cấp lời chúc Happy New Year bằng tiếng Việt.
30|2|Xác định James và Lily Potter là cha mẹ Harry.
31|2|Nêu khoảng thời gian có thể gieo trồng lại sau Roundup.
32|1|Giới thiệu gốm Hy Lạp, chưa giải thích ý nghĩa hoa văn/loại gốm.
33|2|Nêu lý do sử dụng thuốc và rượu liên quan sức khỏe tâm thần.
34|1|Định nghĩa hiến pháp thành văn, chưa giải thích đầy đủ vì sao cần nó.
35|2|Đưa số tử vong trong Nội chiến Hoa Kỳ.
36|2|Liệt kê những vai trò và mục đích của tổng thống.
37|1|Định nghĩa lĩnh vực nội tiết, không giải thích trực tiếp một phòng khám nội tiết là gì.
38|2|Hướng dẫn dùng ipconfig tìm địa chỉ IP.
39|2|Định nghĩa global warming là tăng nhiệt độ trung bình khí quyển.
40|1|Nêu ví dụ cactus có hoa thuộc Opuntia, chưa trình bày hệ thống loại đầy đủ.
41|0|Chỉ có nhiệt độ trung bình nhiều năm, không trả lời nhiệt độ tại thời điểm truy vấn.
42|U|Câu hỏi 'colors in code' thiếu ngữ cảnh; đoạn nói mã màu tóc, không biết có phải mã lập trình.
43|2|Giải thích tăng alkaline phosphatase do tắc nghẽn đường mật.
44|1|Đưa xét nghiệm để chẩn đoán nhồi máu cơ tim, không phải danh mục sàng lọc tim nói chung.
45|2|Liệt kê nhiều nguyên nhân tê tay/chân.
46|1|Có mã vùng 800 miễn phí, nhưng chưa xác định các mã vùng có cước theo yêu cầu.
47|2|Giải thích Hyksos là nhóm người Tây Á không có nguồn gốc Ai Cập.
48|0|Nêu triệu chứng và định nghĩa bipolar, không nêu nguyên nhân.
49|2|Mô tả chức năng thiết bị Echo/Alexa như trợ lý giọng nói.
50|2|Giải thích cortisol điều hòa phản ứng mạch và ảnh hưởng huyết áp.
51|1|Nêu hạng về tốc độ tăng trưởng, không rõ có đúng tiêu chí xếp hạng Charlotte được hỏi.
52|2|Đưa nhận xét trực tiếp so sánh Lenovo với HP về độ bền/giá.
53|2|Nêu các bệnh da gây vết loét trên đầu.
54|0|Chỉ cung cấp ngày trận Bunker Hill, không đưa mốc diễn ra cuộc Revolutionary War.
55|1|Là quảng cáo bán thuyền Grady White; cho biết loại hàng nhưng không giải thích thương hiệu/đặc điểm.
56|2|Mô tả cơ chóp xoay vận động cánh tay và ổn định vai.
57|0|Bài viết về làm thêm giờ tại Maryland, không cho biết tuổi lao động hợp pháp.
58|2|Giải thích thang pH và pH nước tinh khiết gần 7.
59|2|Mô tả nhiệt độ và khí hậu thung lũng Death Valley.
60|0|Bài viết về album Metallica (1991), không phải album đầu tay Kill 'Em All (1983).
61|1|Nêu nguồn địa lý của đất sét Aztec, không chỉ địa điểm có thể mua/tìm.
62|2|Giải thích sự phân rã hạt nhân tự phát là phóng xạ tự nhiên.
63|2|Nêu động cơ chuẩn 2 mã lực ở xe golf điện.
64|2|Đưa tỷ lệ thuế an sinh xã hội và Medicare trừ trong bảng lương Mỹ.
65|2|Định nghĩa nationality và đưa ví dụ quốc tịch.
66|1|Định nghĩa và mục tiêu thuế quan, không nêu thủ tục/cơ chế áp thuế cụ thể.
67|1|Mô tả tương quan sải tay và chiều cao tuổi thiếu niên nhưng thiếu số trung bình chính xác.
68|2|Đưa khoảng tuổi bắt đầu dậy thì theo giới.
69|1|Chỉ định nghĩa Student Growth Objectives ngành giáo dục, không bao quát growth objective chung.
70|2|Giải thích phần mềm tùy biến viết riêng cho một tổ chức.
71|1|Định nghĩa 'conjugate' ở bối cảnh toán học, không chắc phù hợp nghĩa từ chung.
72|2|Giải thích composite objects với cấu trúc/lập trình.
73|U|Từ 'Betts' không có ngữ cảnh; đoạn chỉ nói riêng về nghệ sĩ Dickey Betts.
74|1|Định nghĩa hợp kim C22, không chắc trùng với alloy C được hỏi.
75|0|Giới thiệu ngành assisted living, không mô tả phòng studio trong cơ sở đó.
76|2|Trực tiếp giải thích tại sao cần chính phủ trong xã hội.
77|2|Đưa mức chi phí mái lợp slate theo diện tích.
78|2|Đưa các loại carbohydrate làm ví dụ.
79|2|Nêu các chỉ định thường gặp để cắt VA/adenoids.
80|2|Định nghĩa attribute là tính chất/đặc điểm gán cho người hay vật.
'''
B='''
1|0|Định nghĩa tray, không phải ngăn kéo tủ dresser.
2|2|Xác định ruột non chứa nhung mao villi.
3|2|Giải thích biểu đồ huyết áp theo độ tuổi kèm giá trị tham khảo.
4|0|Mô tả các hệ thống phanh nhưng không cho biết phanh tay tác động lên bánh nào.
5|1|Nêu vai trò gladiator đối với quân đội, không trả lời mục đích chính của đấu sĩ biểu diễn.
6|1|Chỉ đưa một ngưỡng huyết áp người lớn, không trình bày theo nhiều độ tuổi.
7|U|Từ 'switch' không xác định công tắc ô tô hay máy Nintendo; giá công tắc khóa điện chỉ đúng một cách hiểu.
8|0|Đưa nguồn gốc tên Lisa, không cung cấp quốc tịch người tên Lisa nào.
9|2|Giải thích vì sao cần chính phủ.
10|1|Giải thích nghĩa 'crude oil', trong khi từ crude chưa được xác định có nói về dầu hay không.
11|2|Nêu số ngày tháo chỉ theo vị trí vết thương.
12|2|Nêu hội chứng ống cổ chân gây cảm giác nóng rát ở mắt cá.
13|0|Định nghĩa sclera nhưng không cho biết màng phủ lên sclera.
14|1|Trực tiếp bàn việc Spotify có niêm yết nhưng thông tin đã lỗi thời sau khi Spotify lên sàn.
15|1|Nêu công thức và thời gian hưởng trợ cấp Massachusetts, không đưa mức tiền cụ thể.
16|2|Nêu phanh đỗ xe tác động lên bánh sau.
17|2|Xác định ruột non chứa nhung mao và giải thích chức năng.
18|2|Trực tiếp xác định kết mạc (conjunctiva) phủ lên củng mạc.
19|0|Nói về hiệp hội công ty niêm yết Israel, không liên quan Spotify.
20|2|Nêu mức trợ cấp thất nghiệp Massachusetts bằng một nửa tiền lương trung bình tham chiếu.
21|2|Giải thích D.O. là Doctor of Osteopathic Medicine.
22|0|Dùng gladiators ẩn dụ cho cầu thủ bóng đá, không nói về đấu sĩ La Mã.
23|2|Hướng dẫn cách chế tạo và sử dụng beacon trong Minecraft.
24|0|Nói về máy dệt power loom, không liên quan vai trò chính phủ.
25|2|Nêu giới hạn độ tuổi tiêm HPV ở nam theo khuyến cáo trong tài liệu.
26|2|Liệt kê các nguyên nhân gây lớp màng trắng ở lưỡi/miệng.
27|2|Định nghĩa natural radioactivity là phản ứng hạt nhân tự phát.
28|1|Liệt kê thông tin liên hệ Priceline nhưng đoạn trích không chứa số điện thoại.
29|0|Nói về bệnh AAC, không phải tín thuế ACTC.
30|2|Cung cấp số điện thoại dịch vụ khách hàng Priceline.
31|2|Phân biệt taste từ vị giác và flavor gồm cả khứu giác.
32|1|Định nghĩa phóng xạ tổng quát, chưa giải thích tính tự nhiên một cách đầy đủ.
33|0|Bình luận chuyện đi vệ sinh, không cho biết thời gian trung bình.
34|2|Nêu Albert Einstein sinh ngày 14/3 trùng Pi Day.
35|1|Giải thích chức năng chung của chất béo, không phân biệt rõ loại dầu được hỏi.
36|2|Mô tả D.O. là Doctor of Osteopathy sau tên bác sĩ.
37|2|Định nghĩa crude là dạng nguyên liệu thô và các nghĩa khác.
38|2|Nêu tên Kyna nghĩa là brave.
39|2|Giải thích nhiều nguyên nhân gây lớp trắng trên lưỡi/miệng.
40|0|Chỉ định nghĩa electron donor theo phản ứng oxi hóa-khử, không chỉ ra chất cho electron trong lithotrophy.
41|2|Nêu Bryant Bulldogs thi đấu trong Northeast Conference (theo thời điểm bài viết).
42|2|Đưa khoảng nhiệt 0–5°C gây tổn thương lạnh cho cà chua.
43|2|Giải thích vì sao VA/adenoids lớn cần được phẫu thuật.
44|0|Đoạn nói về tên Kyah, không phải Kyna.
45|1|Mô tả nóng rát bàn chân/chân do bệnh thần kinh, chưa trực tiếp đánh giá mắt cá.
46|1|Nêu điều kiện quyên góp được khấu trừ, chưa nói khoản mục khai thuế cụ thể.
47|1|Có phân biệt taste/flavor nhưng diễn giải flavor không chính xác hoặc quá đơn giản.
48|0|Đưa tiểu sử Lisa Ling nhưng không nêu quốc tịch cụ thể.
49|2|Giải thích ACTC là Additional Child Tax Credit trong ngữ cảnh thuế.
50|2|Đề xuất trà, súp, nước uống khi bị cảm lạnh.
51|2|Nêu báo cáo ho ở người sử dụng Crestor.
52|2|Nêu các chất cho electron vô cơ cho quá trình lithotrophy.
53|2|Nêu giá Royal Enfield Classic Stealth Black bằng rupee.
54|2|Nêu nhiễm trùng tái phát và ngưng thở khi ngủ là lý do cắt VA.
55|2|Nêu nước và thức uống nóng phù hợp khi bị cảm.
56|2|Giải thích quyên góp từ thiện thường khai Schedule A chứ không khai chi phí kinh doanh Schedule C.
57|0|Nêu ho do Diovan/ACE inhibitors, không liên quan thuốc Crestor.
58|2|Mô tả công dụng, kích hoạt và hiệu ứng của beacon Minecraft.
59|2|Xác định Bryant football thuộc Northeast Conference theo nguồn văn bản.
60|0|Nói về phí giáo dục và đỗ xe, không phải copay y tế.
61|2|Giải thích nghĩa vụ thu copay của bác sĩ theo quy định/hợp đồng.
62|0|Mô tả nhân viên thuyết phục khách hàng chuyển hợp đồng, không trả lời nhu cầu nhân viên.
63|0|Nói về nhân vật Ice P, không liên quan người sinh ngày Pi Day.
64|1|Mô tả body oils cho da, trong khi 'oil' trong câu hỏi không chỉ rõ loại dầu.
65|1|Mô tả điều kiện vết thương để tháo chỉ nhưng không đưa thời gian tháo cụ thể.
66|0|Nêu dung dịch vệ sinh bồn cầu và thời gian ngâm, không phải thời gian người ngồi toilet.
67|2|Đưa ngưỡng dưới 55°F gây ảnh hưởng sức khỏe cây cà chua.
68|U|Câu hỏi chỉ hỏi 'a switch' không chỉ định Nintendo; giá máy Nintendo Switch phù hợp một nghĩa nhưng không thể xác nhận mục đích.
69|1|Mô tả động lực và điều nhân viên mong muốn; truy vấn gốc rất thiếu ngữ pháp.
70|2|Giải thích dresser là đồ nội thất nhiều ngăn kéo.
71|0|Giá đồng hồ Royal Oak, không phải Royal Enfield Stealth Black.
72|2|Giải thích giới hạn độ tuổi HPV cho nam theo khuyến cáo trong tài liệu.
'''

def parse(data,n):
 out={}
 for raw in data.strip().splitlines():
  idx,label,reason=raw.split('|',2);idx=int(idx)
  if idx in out:raise AssertionError('duplicate number')
  assert label in ('0','1','2','U') and len(reason)>16
  out[idx]=(label,reason)
 assert set(out)==set(range(1,n+1)), (n,set(range(1,n+1))-set(out))
 return out

def load(p):
 with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def save(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def annotate(source,items,path):
 rows=load(SRC/source); assert len(rows)==len(items)
 out=[]
 for i,row in enumerate(rows,1):
  label,why=items[i]
  rr={k:row[k] for k in ['review_id','seed_id','pair_id','original_query','cs_query','doc_id','doc_text']}
  rr.update(ai_relevance_original=label,ai_relevance_cs=label,
    ai_same_information_need='yes',ai_rationale_vi=why,
    ai_confidence='low' if label=='U' else ('medium' if label=='1' else 'high'),
    annotation_source='single_ai_semantic_review',
    human_independent_consensus='not_available',
    adjudication_status='AI_PROPOSAL_NOT_HUMAN_GOLD')
  out.append(rr)
 save(OUT/path,out)
 return {'rows':len(out),'label_distribution':dict(collections.Counter(x['ai_relevance_original'] for x in out)),'doc_pair_uniqueness':len(set((x['seed_id'],x['doc_id']) for x in out)),'uncertain_ids':[x['review_id'] for x in out if x['ai_relevance_original']=='U']}
if __name__=='__main__':
 reports={
 'g3_80':annotate('g3_relevance_review_blind_80.csv',parse(A,80),'g3_relevance_80_AI_semantic_labels.csv'),
 'rq2_72':annotate('g3_rq2_targeted_blind_relevance_review.csv',parse(B,72),'rq2_relevance_72_AI_semantic_labels.csv'),
 }
 (OUT/'annotation_audit.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps(reports,ensure_ascii=False,indent=2))
