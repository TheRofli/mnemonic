import json
from common26 import *
with Server(["-c", "4096", "-t", "2", "--moe-ssd-mb", "1000", "--jinja"], 11493, log=OUT / "_tpl.log") as s:
    pr = get(11493, "/props")
    (OUT / "minicpm5_chat_template.jinja").write_text(pr.get("chat_template", ""), encoding="utf-8")
    body = {"messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER1"}],
            "tools": [{"type": "function", "function": {"name": "Read", "description": "TOOLDESC", "parameters": {"type": "object", "properties": {"p": {"type": "string"}}}}}]}
    r = post(11493, "/apply-template", body)
    (OUT / "minicpm5_rendered_example.txt").write_text(r.get("prompt", ""), encoding="utf-8")
    print(r.get("prompt", "")[:1500])
