"""Context rules applied after the models, as in the app (PinyinRules.kt; from the 2026-12-17 pinyin study).
rule(text, i, pred) -> reading, or None for no opinion."""
import re
PRON = '我你他她它咱'


def rule(t, i, pred):
    c = t[i]
    prev = t[i - 1] if i else '#'
    nxt = t[i + 1] if i + 1 < len(t) else '#'
    prev2 = t[max(0, i - 2):i]
    near = t[max(0, i - 6):i]
    if c == '得':  # modal "must": 我得走了, 还得等五年
        if (prev in PRON + '们就还也都总可必又全准' or prev2 in ('一定', '肯定', '迟早', '大概', '可能', '恐怕', '真的', '现在')) \
                and nxt not in '#到出知以了很太多好不住起过奖分益失主罪胜手意宠力当体逞悉亏，。？！':
            return 'dei3'
    if c == '调':  # adjusting a setting: 调至二十度, 调到中央四台
        if nxt in '至为成' and nxt != '#':
            return 'tiao2'
        if nxt == '到' and (re.search('温度|频道|声音|音量|亮度|空调', near) or re.match('[零一二三四五六七八九十两负中第频]', t[i + 2:i + 3])):
            return 'tiao2'
        if nxt in '大小高低' and re.search('温度|声音|音量|亮度|空调', near):
            return 'tiao2'
    if c == '着' and prev in '穿戴蒙拿抱握' and nxt != '装':  # 穿着一件, 戴着手表
        return 'zhe5'
    if c == '曝' and nxt != '晒' and prev != '一':  # 被曝, 自曝, 网曝
        return 'bao4'
    if c == '於':
        return 'yu2'
    if c == '大' and pred == 'dai4' and nxt not in '夫王黄':  # pinyin-pro: 大城市 -> dài
        return 'da4'
    return None
