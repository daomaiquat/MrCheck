"""Frozen V5.6 experimental rules. No network or data access."""
import re

def decide(s, t):
    """Only inspect source and candidate, never the reference or label."""
    if s == t:
        return 'unchanged'
    if re.search(r'["“”«»\[\]]', s):
        return 'review'
    # Require a single deletion/substitution, including exact surrounding text.
    if re.match(r'^(?:Nhân (?:ngày|dịp)|Trong lúc|Mặc dù|Mặc dầu|Tuy|Dù)\b',s):
        if re.search(r', (?:cho )?nên (?!nhớ\b|biết\b|chăng\b|làm\b|cân nhắc\b)',s):
            if re.sub(r', (?:cho )?nên ', ', ',s,count=1)==t:
                return 'connector'
    if re.search(r'\bkhông (?:chỉ|những)\b[^,;.!?]+ nên còn ',s,re.I):
        if s.replace(' nên còn ',' mà còn ',1)==t:
            return 'paired'
    if re.match(r'^Chính (?!vì |xác |sách ).+? là cũng có thể ',s) and s.replace(' là cũng có thể ',' cũng có thể ',1)==t:
        return 'redundant_la'
    if (re.search(r'\bđối với [^,;.!?]+ thì bị ',s,re.I)
        and not re.search(r'\b(nếu|hễ|khi|mà|cứ|giả sử|còn)\b',s,re.I)
        and s.replace(' thì bị ',' bị ',1)==t):
        return 'relative_clause'
    return 'review'

def rule(s,t):
    if s==t: return 'same'
    if re.search(r'["“”«»\[\]]',s): return 'review'
    # Do not accept extra rewrites along with the structural change.
    if re.findall(r'\d+|\b(?:không|chưa|chẳng|đừng|chớ|phải|có thể|sẽ|đã)\b',s,re.I)!=re.findall(r'\d+|\b(?:không|chưa|chẳng|đừng|chớ|phải|có thể|sẽ|đã)\b',t,re.I):
        return 'review'
    old=decide(s,t)
    if old=='connector' and not re.search(r', (?:cho )?nên (?:[\w ]{1,45} )?(?:vẫn|đã|phải|sẽ|đang|phát động|tổ chức|triển khai|khởi công)\b',s):
        return 'review'
    if old!='review': return old
    if s.count('. Để ')==1 and s.replace('. Để ',' để ')==t:
        left,right=s.split('. Để ')
        if (len(left.split())>=4 and left[-1].islower()
            and re.search(r'\b(?:đang|đã|sẽ|vừa)\b',left)
            and re.fullmatch(r'(?:tiếp tục|hỗ trợ|giúp|cải thiện|đảm bảo|tăng cường|phục vụ) [\w -]+[.]{1,3}',right)):
            return 'purpose'
    if (re.search(r'\b(?:tăng|giảm|thêm)\b.*\d+ (?:nâng|đưa) tổng\b.*\d',s)
        and re.sub(r'(\d) ((?:nâng|đưa) tổng\b)',r'\1, \2',s,count=1)==t):
        return 'result_comma'
    if (re.match(r'^(?:Do|Vì) [^,;.!?]+ nên làm cho [^,;.!?]+ (?:phải|bị|được) ',s)
        and s.replace(' nên làm cho ',' nên ',1)==t):
        return 'causal'
    return 'review'

def select(s,base,options):
    if base!=s: return base,'v4'
    ok={t:rule(s,t) for t in options if t!=s}
    passed={t:k for t,k in ok.items() if k!='review'}
    if len(passed)==1: return next(iter(passed.items()))
    return s,('conflict' if passed else 'review' if ok else 'same')

def cautious(s,base,options):
    t,why=select(s,base,options)
    if why=='connector':
        # Require an explicit subject and a nearby predicate marker.
        clause=re.split(r', (?:cho )?nên ',s,maxsplit=1)[-1]
        if not re.match(r'(?:(?:tôi|ta|mình|chúng ta|chúng tôi|họ|anh|chị|em|bác|đoàn|đội|nhóm|hội nghị|trường|xe|tàu|máy|khách|công ty|lượng khách|hai nhân viên|các em|hợp tác xã|các hộ|ban tổ chức)\b)(?: \w+){0,3} (?:vẫn|đã|đang|phải|sẽ|phát động|tổ chức|triển khai|khởi công)\b',clause):
            return s,'review_advice'
    return t,why

def local(s,v4):
    if re.search(r'["“”«»\[\]\n]',s):
        return v4,'baseline'
    # Prefer a minimal repair only if v4 left the repetition or added an intensifier.
    dup=re.search(r'\b(chưa|sẽ|đã|đang) \1\b',s)
    if dup:
        short=s[:dup.start()]+dup[1]+s[dup.end():]
        if v4 in (s,s[:dup.start()]+'vẫn '+dup[1]+s[dup.end():]):
            return short,'repeat'
    if v4!=s:
        return v4,'baseline'
    proposed=set()
    def offer(t):
        if t!=s: proposed.add(t)
    if re.search(r'\bkhông (?:những|chỉ)\b[^,;.!?]+ nên còn ',s,re.I):
        offer(s.replace(' nên còn ',' mà còn ',1))
    if re.match(r'^Chính (?:các|những|người|đội|nhóm|đại diện|ban|tổ|hộ|khách|tài xế)\b[^,;.!?]+? là cũng có thể ',s):
        offer(s.replace(' là cũng có thể ',' cũng có thể ',1))
    if s.startswith(('Do ','Vì ')):
        offer(s.replace(' nên làm cho ',' nên ',1))
    if '. Để ' in s:
        offer(s.replace('. Để ',' để ',1))
    offer(re.sub(r'(\d) ((?:nâng|đưa) tổng\b)',r'\1, \2',s,count=1))
    t,why=cautious(s,v4,sorted(proposed))
    if t!=s: return t,why
    if re.fullmatch(r'Nếu [^,;.!?]+ nên (?:bạn|quý khách|khách|anh|chị|em|mọi người) hãy [^;.!?]+[.!]',s):
        return s.replace(' nên ',' thì ',1),'condition'
    if re.fullmatch(r'Qua (?:đợt|cuộc|bản|kết quả) [^,;.!?]+ (?:đã )?cho thấy [^;.!?]+\.',s):
        return s[4].upper()+s[5:],'subject'
    if re.search(r'\bđược (?:ngăn cách|chia tách) (?:một|hai) (?:tấm|vách|bức|lớp|hàng) ',s):
        return re.sub(r'(được (?:ngăn cách|chia tách)) (?=(?:một|hai) (?:tấm|vách|bức|lớp|hàng) )',r'\1 bằng ',s,count=1),'instrument'
    if re.search(r'\bđược yêu cầu phải (?:nộp|gửi|xuất trình|mang) phải ',s):
        return re.sub(r'(được yêu cầu phải (?:nộp|gửi|xuất trình|mang)) phải ',r'\1 ',s,count=1),'modal'
    if re.search(r'\w\.\.$',s) and not re.match(r'^(?:Truy cập|Nguồn|Tham khảo|Xem thêm)\b',s):
        return s[:-1],'period'
    return v4,'baseline'

def pair_rule(s,t):
    if s==t: return 'same'
    if re.search(r'["“”«»\[\]]',s): return 'review'
    # Only accept one precisely bounded operation, with the rest unchanged.
    if s.endswith('.') and not s.endswith('..') and t==s[:-1]+'?' and re.search(
        r'(?:^|[.!?] +)(?:(?:tuy nhiên|vậy|thế thì),? )?(?:tại sao|vì sao|bao giờ|bằng cách nào)\b[^.!?;]+\.$',s,re.I):
        return 'direct_question'
    if s.count(', (')==1 and ', (' in s and s.replace(', (',' (',1)==t and t.endswith(').') and '(' not in t.split(' (')[0]:
        return 'parenthesis'
    if re.match(r'^(?:Đề nghị|Yêu cầu) (?:các|mọi|tất cả) [^,;:.!?]+ cần \w',s) and s.replace(' cần ',' ',1)==t:
        return 'double_directive'
    if re.match(r'^Phải để (?:cho )?[^,;!?]+, [^,;!?]+ đã ',s) and t=='Để '+s[len('Phải để '):]:
        return 'purpose'
    for prefix in ('Dưới ','Qua ','Trong ','Với ','Nhờ ','Từ ','Bằng '):
        if not s.startswith(prefix): continue
        rest=s[len(prefix):]
        if (rest and rest[0].islower() and t==rest[0].upper()+rest[1:]
            and re.match(r'^[^,;:!?]{3,90} đã (?:giúp|cho thấy|chứng minh|khiến|làm cho) ',rest)
            and not re.search(r'\b[A-ZĐ][a-zà-ỹ]* đã ',rest)
            and not re.search(r'\b(?:tôi|họ|anh|chị|chúng ta|chúng tôi|ông|bà|em|bạn) đã ',rest)):
            return 'subject_candidate'
    return 'review'

def pick(s,a,b):
    good={x:pair_rule(s,x) for x in (a,b) if x!=s and pair_rule(s,x)!='review'}
    if len(good)==1:return next(iter(good.items()))
    return s,('conflict' if good else 'same' if a==b==s else 'review')
