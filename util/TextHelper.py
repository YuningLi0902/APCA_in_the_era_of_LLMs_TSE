import re


def ExtractLabelContainer(text, label_name):
    pattern = rf"<{label_name}(\s+[^>]*)?>(.*?)</{label_name}>"
    matches = re.findall(pattern, text, re.DOTALL)
    return [match[1] for match in matches]
