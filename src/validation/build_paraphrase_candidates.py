"""100 individually authored English paraphrase candidates, NOT fabricated two-human consensus.
Candidates retain original information need; rows flagged review remain out-of-scope
for strict same-meaning controls pending independent adjudication.
"""
from pathlib import Path
import csv,json,collections
SRC=Path('/mnt/data/G3_Four_Validation_Tasks/templates/paraphrase_control_100.csv')
DST=Path('/mnt/data/G3_AI_Review_Deliverable/paraphrase_control_100_AI_proposed.csv')
# index | English alternative | focus changed | proposal: yes/unsure | note
RAW='''
1|In what place was Paul Newman born?|born / in what place|yes|Giữ câu hỏi về địa điểm sinh.
2|Where was the Mediterranean gecko first introduced?|where introduced|yes|Giữ loài và câu hỏi địa điểm du nhập.
3|Which telephone area codes involve toll calls?|which area codes|yes|Giữ loại cuộc gọi và mã vùng.
4|When did MS gain statehood?|become a state / gain statehood|yes|Giữ nguyên viết tắt MS không tự mở rộng tên bang.
5|Which form of folate is associated with MTHFR?|known as / associated with|unsure|Câu nguồn có khả năng nhầm gen MTHFR với dạng folate; cần làm rõ trước khi đối chứng.
6|Between Saturn and Neptune, which planet is colder?|which is colder|yes|Giữ hai hành tinh cần so sánh.
7|What vitamins are considered important?|which vitamins / what vitamins|yes|Giữ mục tiêu liệt kê vitamin quan trọng.
8|What share is deducted for taxes?|what percentage / what share|yes|Giữ câu hỏi về tỷ lệ khấu trừ thuế.
9|Which mammals feed on birds?|eat / feed on|yes|Giữ quan hệ ăn thịt chim.
10|What type of code is used by AbanteCart?|kind of coding / type of code|yes|Không tự quy định ngôn ngữ lập trình.
11|How is the weather in the Dominican Republic?|what is the weather like / how is the weather|yes|Giữ cùng địa danh và câu hỏi khí hậu.
12|How warm or cold is Flagstaff, Arizona?|temperature / how warm or cold|yes|Không thêm ngày vào câu nguồn.
13|What are the latest trends for kitchen cabinets?|new trend / latest trends|yes|Giữ chủ đề xu hướng tủ bếp.
14|Who was the fiddle player for Boxcar Willie?|played fiddle / fiddle player|yes|Giữ người được hỏi.
15|Which actor portrayed Howard's mother?|played / portrayed|yes|Giữ nhân vật Howard và vai mẹ.
16|What does psychic remote viewing mean?|what is / what does mean|yes|Giữ khái niệm.
17|How is motor dyspraxia defined?|what is / how defined|yes|Giữ khái niệm y học.
18|For what conditions is acyclovir prescribed?|used for / prescribed for|yes|Giữ hỏi công dụng thuốc.
19|What is MCA and are the weekly paychecks fake?|original question structure|unsure|Câu nguồn kết hợp hai mục đích không rõ quan hệ; chưa coi là đối chứng hợp lệ.
20|What does institutional discrimination mean?|what is / what does mean|yes|Giữ định nghĩa khái niệm.
21|What is the source of real insulin?|where does come from / source|yes|Giữ ý hỏi nguồn insulin.
22|Why did gladiators exist?|what was the purpose / why exist|yes|Giữ ý hỏi mục đích.
23|How do you use a beacon in Minecraft?|what to do / how use|yes|Giữ đối tượng beacon trong Minecraft.
24|What should I do about a sore wrist?|what to do for / what should I do|yes|Giữ yêu cầu giải pháp đau cổ tay.
25|At what temperatures do tomato plants get damaged?|temperature damages / get damaged|yes|Giữ ngưỡng nhiệt gây hại cà chua.
26|Which restaurant appears in Seinfeld?|restaurant in / restaurant appears|yes|Giữ tác phẩm Seinfeld.
27|What is the purpose of a president?|what is president for / purpose|yes|Giữ mục đích/vai trò tổng thống.
28|Who or what is LegalShield?|who is / who or what|yes|Giữ thực thể LegalShield.
29|What is the restaurant industry's current ratio?|current ratio for restaurants industry|yes|Giữ chỉ số tài chính current ratio.
30|At what time is curfew for minors in Hawaii?|what is curfew / at what time|yes|Giữ giới hạn độ tuổi và địa điểm.
31|What is the conflict in Sleeping Beauty?|conflict about / conflict in|yes|Giữ tác phẩm và xung đột.
32|What does smsvchost.exe refer to?|what is / refers to|yes|Giữ tệp tiến trình cụ thể.
33|What is Sealaska Corporation as an organization?|what is / as organization|yes|Giữ tên doanh nghiệp và yêu cầu giải thích.
34|Who portrayed Luke on General Hospital?|played / portrayed|yes|Giữ nhân vật, phim.
35|Which actress portrays Archie's mother in Riverdale?|who plays / actress portrays|yes|Giữ vai và phim.
36|How much does one year of HIV/AIDS treatment cost?|cost yearly / one year cost|yes|Giữ đơn vị năm điều trị.
37|What is the cost of a child's Cineplex ticket?|cost for child / child's ticket|yes|Giữ dịch vụ Cineplex.
38|What does LMIS stand for or mean?|what is / stand for or mean|yes|Không tự chọn một nghĩa cho viết tắt.
39|For what is diflorasone diacetate cream prescribed?|used for / prescribed for|yes|Giữ loại kem và công dụng.
40|How many people died in the Columbine massacre?|killed how many / how many died|yes|Giữ sự kiện, không tự loại người gây án.
41|When did American blues music originate?|when originated / when did originate|yes|Giữ câu hỏi mốc xuất hiện nhạc blues Mỹ.
42|What motor size is needed for an electric golf cart?|size electric motor / motor size needed|yes|Giữ yêu cầu cỡ động cơ xe golf.
43|What is the highest allopurinol dosage?|max dose / highest dosage|yes|Giữ câu hỏi liều tối đa.
44|Who serves as president of Switzerland?|who is president / who serves|yes|Giữ vị trí và quốc gia.
45|Who performs Arabian Nights in Aladdin?|who sings / who performs|yes|Giữ bài hát và phim.
46|Among Mazzini, Garibaldi, and Cavour, who unified Italy?|who unified / among|yes|Giữ ba phương án và quốc gia.
47|Why do German families receive Kindergeld?|why is provided / why receive|yes|Giữ chính sách và đối tượng.
48|For what reason was napalm used during the Vietnam War?|why used / for what reason|yes|Giữ chiến tranh Việt Nam và napalm.
49|Which gardening zone does South Korea belong to?|what zone / which zone|yes|Giữ địa điểm và tiêu chí gardening zone.
50|What does 'in semper' signify in Latin?|what does mean / signify|yes|Giữ nguyên cụm Latin chưa chắc đúng cấu trúc.
51|How is 'Hispanic' defined?|what does mean / defined|yes|Giữ yêu cầu định nghĩa.
52|What are Cuban links referring to?|what are / referring to|yes|Giữ cụm từ Cuban links.
53|How do you say 'Happy New Year' in Vietnamese?|vietnamese a happy new year|unsure|Câu nguồn quá rút gọn, cần xác minh rằng mục tiêu là dịch lời chúc.
54|What kinds of Java fonts are there?|types / kinds|yes|Giữ nghĩa Java fonts, không tự đổi thành javascript.
55|How is hello said in Swedish?|word said hello / said in Swedish|yes|Giữ câu hỏi cách nói chào.
56|When does the Northwoods transfer station open and close?|hours / open and close|yes|Giữ cơ sở và thời gian hoạt động.
57|What are the names for flags in French?|names in French / names for flags|yes|Giữ yêu cầu tên bằng tiếng Pháp.
58|Which is the largest U.S. state in the new twenty?|largest state in usa new twenty|unsure|Cụm 'new twenty' không rõ nghĩa; không nên tự loại hoặc diễn giải.
59|Which sectors are biggest in North Carolina?|largest industries / biggest sectors|yes|Giữ ngành và địa phương.
60|How much beef is consumed in the United States?|beef eaten / beef consumed|yes|Giữ khối lượng tiêu thụ thịt bò.
61|Where are microtubules formed?|formation occur / formed|yes|Giữ vị trí hình thành vi ống.
62|Which places did the tsunami strike?|where hit / places strike|yes|Giữ tham chiếu tsunami không xác định sự kiện.
63|Where can I locate Aztec healing clay?|find / locate|yes|Giữ đối tượng sản phẩm.
64|What is meant by natural radioactivity?|define / what is meant by|yes|Giữ khái niệm vật lý.
65|On what date is Dula's birthday?|when is birthday / on what date|yes|Giữ tên Dula.
66|Which organs are located inside the human body?|organs inside / located inside|yes|Giữ phạm vi nội tạng.
67|What does the name Blackburn mean?|what's the meaning / what does mean|yes|Giữ tên riêng Blackburn.
68|In what year or years did the Sonics win a championship?|what years / in what years|yes|Giữ đội Sonics và chiến thắng.
69|At which hotel did JFK propose to Jackie?|which hotel / at which hotel|yes|Giữ JFK, Jackie, sự kiện cầu hôn.
70|Which wheels are operated by the parking brake?|what wheel brakes use / which wheels|yes|Giữ cơ chế phanh đỗ.
71|Which shops are in the Manchester, NH mall?|stores / shops|yes|Giữ địa điểm mall Manchester.
72|Who are the Bantu people?|who are the Bantu|yes|Giữ nhóm người Bantu.
73|In what month does winter begin in New Zealand?|what month starts / month begins|yes|Giữ mùa, địa điểm.
74|What type of cancer does Patrick have?|what kind of cancer / what type|yes|Giữ tên Patrick dù câu nguồn không xác định người.
75|Which islands contain pine trees?|islands have / islands contain|yes|Giữ câu hỏi về đảo có cây thông.
76|Who owns the City Market grocery stores?|who owned by / who owns|yes|Giữ chuỗi bán lẻ.
77|What phone number reaches Priceline customer service?|customer service number / phone number|yes|Giữ số hotline Priceline.
78|What does CTO systems mean?|CTO systems meaning / what does mean|yes|Giữ nguyên thuật ngữ CTO systems.
79|What does nationality mean?|what is nationality / what does mean|yes|Giữ yêu cầu định nghĩa.
80|How does the process of imposing a tariff work?|mechanism / how process works|yes|Giữ phạm vi cơ chế áp thuế.
81|On what date was the first comic book released?|when released / on what date|yes|Giữ sự kiện phát hành đầu tiên.
82|By when is a REAL ID required for air travel?|when required to fly / by when|yes|Giữ hạn sử dụng REAL ID khi bay.
83|Which organ has villi?|which of the following organs contains villi?|yes|Giữ mục tiêu xác định cơ quan, dù danh sách lựa chọn không có trong nguồn.
84|Who proposed punctuated equilibrium?|who came up with / who proposed|yes|Giữ lý thuyết.
85|Which shovel works best for digging palm trees?|best shovel to dig palms / works best|yes|Giữ dụng cụ đào cây cọ.
86|What is a surety bond, and how does it function?|what is and how works / function|yes|Giữ hai phần câu hỏi.
87|What conditions is milk thistle used to treat?|useful in treating / conditions treated|yes|Giữ loại dược thảo.
88|Why is a written constitution necessary?|why do we need / why necessary|yes|Giữ câu hỏi lý do cần hiến pháp thành văn.
89|What are the reasons for removing my adenoids?|why should removed / reasons removing|yes|Giữ chỉ định phẫu thuật VA.
90|What benefits can women get from taking DIM?|women benefits / what benefits|yes|Giữ giới và chất bổ sung DIM.
91|What can cause a burning feeling in my ankle?|causes burning sensation / what can cause|yes|Giữ vị trí mắt cá và triệu chứng.
92|What name is given to replicated DNA strands?|duplicated strands called / name given|yes|Giữ thuật ngữ DNA.
93|What tissue types are found in skin?|tissues found / tissue types|yes|Giữ mô trong da.
94|How many calories does a serving of jelly contain?|calories in serving / how many|yes|Giữ đơn vị serving và thực phẩm.
95|Which iMac application can play WMV files?|what application to play / which application|yes|Giữ hệ máy iMac và WMV.
96|What causes vasospasms?|caused by what / what causes|yes|Giữ hiện tượng co thắt mạch.
97|What drinks are good to have when I have a cold?|things to drink / what drinks are good|yes|Giữ mục tiêu đồ uống khi cảm.
98|Which states recognize common-law marriage as legal?|legal in what states / which recognize|yes|Giữ trạng thái hợp pháp ở tiểu bang.
99|How is the word 'signed' defined in Idaho?|Idaho definition of signed / defined in Idaho|yes|Giữ ràng buộc địa phương.
100|On average, how long does a person sit on the toilet?|average time to sit / average how long|yes|Giữ câu hỏi thời lượng trung bình.
'''

def parse():
 data={}
 for s in RAW.strip().splitlines():
  id_,text,span,status,why=s.strip().split('|',4);i=int(id_)
  assert i not in data and status in ('yes','unsure')
  data[i]=(text,span,status,why)
 assert set(data)==set(range(1,101))
 return data
with SRC.open(encoding='utf-8-sig',newline='') as f:orig=list(csv.DictReader(f))
assert len(orig)==100
mapped=parse();out=[]
for i,row in enumerate(orig,1):
 text,span,status,why=mapped[i]
 assert text.lower()!=row['original_en_query'].lower()
 rr={k:v for k,v in row.items() if k not in ('meaning_preserved_reviewer1','meaning_preserved_reviewer2','adjudicated_meaning_preserved')}
 rr.update(proposed_en_same_language_paraphrase=text,changed_en_span=span,
  ai_meaning_preserved_proposal=status,ai_rationale_vi=why,
  annotation_source='single_ai_semantic_review',human_adjudicated_meaning_preserved='',
  status='AI_PROPOSED_REVIEW_NEEDED' if status=='unsure' else 'AI_PROPOSED_NOT_HUMAN_APPROVED')
 out.append(rr)
with DST.open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print('total',len(out),'suggested preserved',sum(x['ai_meaning_preserved_proposal']=='yes' for x in out),'uncertain',[x['control_id'] for x in out if x['ai_meaning_preserved_proposal']=='unsure'])
