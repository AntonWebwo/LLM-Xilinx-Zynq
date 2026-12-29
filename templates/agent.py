import json, re, subprocess, sys, urllib.request

SERVER = "http://127.0.0.1:8080/v1/chat/completions"
SYSTEM = ("Ты — SoftAI, помощник для OS SoftAlton. У тебя есть инструмент run_shell_command. "
          "Когда пользователь просит выполнить системную команду или узнать состояние системы, "
          "вызови инструмент. Не выдумывай результат — программа выполнит команду и вернёт его тебе. "
          "На обычные вопросы отвечай напрямую, без инструмента.")

TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
MAX_TOOL_OUTPUT = 4000
MAX_NEW_TOKENS = 256

DEBUG = "--debug" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--debug"]

def dbg(*a):
    if DEBUG:
        print(*a)

def call_model(messages):
    data = json.dumps({
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": MAX_NEW_TOKENS,
    }).encode()
    req = urllib.request.Request(SERVER, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]

def run_agent(user_input):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_input},
    ]
    dbg(f"\n>>> {user_input}")
    reply = call_model(messages)
    dbg(f"[модель] {reply}")
    messages.append({"role": "assistant", "content": reply})

    m = TOOL_RE.search(reply)
    if not m:
        print(f"[ответ] {reply}")
        return reply

    try:
        call = json.loads(m.group(1))
        cmd = call["arguments"]["command"]
    except Exception as e:
        dbg(f"[ошибка разбора] {e}")
        print(f"[ответ] {reply}")
        return reply

    dbg(f"[выполняю] {cmd}")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, timeout=10)
        raw = (result.stdout or b"") + (result.stderr or b"")
        try:
            output = raw.decode("utf-8")
        except UnicodeDecodeError:
            output = raw.decode("cp1251", errors="replace")
        output = output.strip() or "(пусто)"
    except subprocess.TimeoutExpired:
        output = "(таймаут: команда выполнялась дольше 10 секунд)"
    except Exception as e:
        output = f"(ошибка выполнения: {e})"

    if len(output) > MAX_TOOL_OUTPUT:
        output = output[:MAX_TOOL_OUTPUT] + f"\n... (обрезано, всего {len(output)} символов)"
    dbg(f"[результат]\n{output}")

    messages.append({"role": "tool", "content": output})
    final = call_model(messages)
    print(f"[ответ] {final}")
    return final

if __name__ == "__main__":
    if ARGS:
        run_agent(" ".join(ARGS))
    else:
        while True:
            try:
                q = input("\nВы: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                continue
            run_agent(q)