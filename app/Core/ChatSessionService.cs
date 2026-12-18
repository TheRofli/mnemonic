using System.Diagnostics;
using System.Text;
using System.Text.Json;

namespace Mnemonic.App.Core;

public sealed record ChatSamplingOptions(
    double Temperature = 0.60,
    double TopP = 0.95,
    double MinP = 0.05,
    double RepeatPenalty = 1.00,
    bool AntiLoop = true,
    int ReasoningBudget = 0,
    bool BlockCjk = true,
    int TopK = 0 // v9.2.2: the model's recommended top-k (0 = the engine's default)
);

public sealed record ChatMessage(
    string Id,
    string Role,       // "user" | "assistant"
    string Content,
    string Reasoning,
    double TokPerSec,
    bool IsStreaming,
    string? Error
);

public sealed record ChatDeltaEvent(
    string MessageId,
    string? DeltaText,
    string? ReasoningDelta,
    double TokPerSec,
    bool Done,
    string? Error
);

public sealed class ChatSessionService : IDisposable
{
    private readonly HttpClient _http;
    private readonly object _lock = new();
    private readonly List<ChatMessage> _messages = new();
    private CancellationTokenSource? _activeCts;

    public ChatSessionService(HttpClient? http = null)
    {
        _http = http ?? new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
    }

    public IReadOnlyList<ChatMessage> Messages
    {
        get { lock (_lock) return _messages.ToList(); }
    }

    public bool IsGenerating
    {
        get { lock (_lock) return _activeCts != null; }
    }

    public event Action<ChatDeltaEvent>? DeltaReceived;

    /// <summary>
    /// True when the text contains CJK ideographs, kana, Hangul or fullwidth forms.
    /// When the conversation has none, the engine is asked to ban those tokens (mnemonic_ban_cjk),
    /// so Chinese-heavy base models (MiniCPM, Qwen, Nanbeige) never drift into Chinese mid-answer.
    /// </summary>
    public static bool ContainsCjk(string? text)
    {
        if (string.IsNullOrEmpty(text)) return false;
        foreach (char ch in text)
        {
            if ((ch >= (char)0x3000 && ch <= (char)0x9FFF) ||   // CJK punctuation, kana, ideographs
                (ch >= (char)0xAC00 && ch <= (char)0xD7AF) ||   // Hangul syllables
                (ch >= (char)0xFF00 && ch <= (char)0xFFBF))     // fullwidth / halfwidth forms
                return true;
        }
        return false;
    }

    public static object BuildRequestPayload(
        string modelName,
        List<object> apiMessages,
        ChatSamplingOptions? sampling = null,
        bool conversationHasCjk = false)
    {
        var opt = sampling ?? new ChatSamplingOptions();
        double temp = AppSettings.ValidateChatTemperature(opt.Temperature);
        double topP = AppSettings.ValidateChatTopP(opt.TopP);
        double minP = AppSettings.ValidateChatMinP(opt.MinP);
        double rep = AppSettings.ValidateChatRepeatPenalty(opt.RepeatPenalty);
        int thinkCap = AppSettings.ValidateChatReasoningBudget(opt.ReasoningBudget);

        var dict = new Dictionary<string, object>
        {
            ["model"] = string.IsNullOrWhiteSpace(modelName) ? "mnemonic" : modelName,
            ["messages"] = apiMessages,
            ["stream"] = true,
            ["temperature"] = temp,
            ["top_p"] = topP,
            ["min_p"] = minP,
            ["repeat_penalty"] = rep,
            ["repeat_last_n"] = 128,
            ["timings_per_token"] = true,
        };
        if (opt.TopK > 0)
        {
            dict["top_k"] = AppSettings.ValidateChatTopK(opt.TopK);
        }
        if (opt.AntiLoop)
        {
            // Code-safe llama.cpp DRY anti-repetition: only fires on 6+ consecutive repeated tokens (allowed_length=5)
            // within a local 256-token window, with zero presence_penalty so Python/Russian syntax never triggers CJK/tool drift.
            dict["dry_multiplier"] = 0.40;
            dict["dry_base"] = 1.75;
            dict["dry_allowed_length"] = 5;
            dict["dry_penalty_last_n"] = 256;
        }
        if (thinkCap > 0)
        {
            dict["reasoning_budget_tokens"] = thinkCap;
        }
        if (opt.BlockCjk && !conversationHasCjk)
        {
            dict["mnemonic_ban_cjk"] = true;
        }
        return dict;
    }

    /// <summary>
    /// Detects runaway degenerate repetition loops (e.g. `throwSpeed = 0;` repeated 8+ times consecutively,
    /// a 24..200-char span repeated 6+ times consecutively, or since v9.2.2 a 201..3000-char block repeated 4+ times:
    /// mneme-1 closed a reply with "Let me write. / Final. / I'll write the response. ..." 372 characters long, 14 times)
    /// so the chat auto-stops cleanly.
    /// </summary>
    public static bool DetectDegenerateLoop(string text)
    {
        if (string.IsNullOrEmpty(text) || text.Length < 120) return false;

        // 1. Identical consecutive non-trivial lines (e.g., 8+ lines of "throwSpeed = 0;")
        int scanStart = Math.Max(0, text.Length - 2400);
        string tail = text[scanStart..];
        var lines = tail.Split('\n');
        if (lines.Length >= 9)
        {
            int consec = 1;
            string prev = "";
            for (int i = lines.Length - 2; i >= 0; i--)
            {
                string cur = lines[i].Trim();
                if (cur.Length < 5)
                {
                    if (cur.Length == 0) continue; // ignore blank separators inside line loops
                    break;
                }
                if (prev.Length == 0)
                {
                    prev = cur;
                    consec = 1;
                }
                else if (string.Equals(cur, prev, StringComparison.Ordinal))
                {
                    consec++;
                    if (consec >= 8) return true;
                }
                else
                {
                    break;
                }
            }
        }

        // 2. Contiguous suffix period check: same substring of length 24..200 repeated >= 6 times back-to-back
        int len = tail.Length;
        int maxPeriod = Math.Min(200, len / 6);
        for (int p = 24; p <= maxPeriod; p++)
        {
            bool match = true;
            for (int k = 1; k < 6 && match; k++)
            {
                if (!tail.AsSpan(len - p, p).SequenceEqual(tail.AsSpan(len - (k + 1) * p, p)))
                {
                    match = false;
                }
            }
            if (match) return true;
        }

        // 3. v9.2.2: long blocks (a paragraph of filler lines) repeated >= 4 times back-to-back in the last 12K characters
        string wide = text.Length > 12000 ? text[^12000..] : text;
        int wlen = wide.Length;
        int maxLong = Math.Min(LongLoopMaxPeriod, wlen / LongLoopRepeats);
        for (int p = 201; p <= maxLong; p++)
        {
            var last = wide.AsSpan(wlen - p, p);
            bool match = true;
            for (int k = 1; k < LongLoopRepeats && match; k++)
            {
                if (!last.SequenceEqual(wide.AsSpan(wlen - (k + 1) * p, p))) match = false;
            }
            if (match) return true;
        }

        return false;
    }

    /// <summary>v9.2.2: the longest repeating block the loop guard looks for, and how many repeats make a loop.</summary>
    public const int LongLoopMaxPeriod = 3000;
    public const int LongLoopRepeats = 4;

    public static IEnumerable<(string? Content, string? Reasoning, double? ServerTps, bool Done)> ParseSseLines(IEnumerable<string> lines)
    {
        foreach (var raw in lines)
        {
            if (string.IsNullOrWhiteSpace(raw)) continue;
            string line = raw.Trim();
            if (!line.StartsWith("data:", StringComparison.Ordinal)) continue;
            string data = line[5..].Trim();
            if (data == "[DONE]")
            {
                yield return (null, null, null, true);
                yield break;
            }

            string? content = null;
            string? reasoning = null;
            double? serverTps = null;
            bool parsedOk = false;
            try
            {
                using var doc = JsonDocument.Parse(data);
                if (doc.RootElement.TryGetProperty("timings", out var timEl) &&
                    timEl.ValueKind == JsonValueKind.Object &&
                    timEl.TryGetProperty("predicted_per_second", out var ppsEl) &&
                    ppsEl.ValueKind == JsonValueKind.Number)
                {
                    double v = ppsEl.GetDouble();
                    if (v > 0.0 && double.IsFinite(v)) serverTps = Math.Round(v, 1);
                }
                if (doc.RootElement.TryGetProperty("choices", out var choices) &&
                    choices.ValueKind == JsonValueKind.Array &&
                    choices.GetArrayLength() > 0)
                {
                    var first = choices[0];
                    if (first.TryGetProperty("delta", out var delta) && delta.ValueKind == JsonValueKind.Object)
                    {
                        if (delta.TryGetProperty("content", out var cEl) && cEl.ValueKind == JsonValueKind.String)
                        {
                            content = cEl.GetString();
                        }
                        if (delta.TryGetProperty("reasoning_content", out var rEl) && rEl.ValueKind == JsonValueKind.String)
                        {
                            reasoning = rEl.GetString();
                        }
                        parsedOk = content != null || reasoning != null;
                    }
                }
            }
            catch
            {
                // Ignore malformed SSE JSON fragments cleanly
            }

            if (parsedOk)
            {
                yield return (content, reasoning, serverTps, false);
            }
        }
    }

    public Task SendAsync(string userText, string systemPrompt, int port, string modelName) =>
        SendAsync(userText, systemPrompt, port, modelName, sampling: null);

    public async Task SendAsync(string userText, string systemPrompt, int port, string modelName, ChatSamplingOptions? sampling)
    {
        if (string.IsNullOrWhiteSpace(userText)) return;
        Stop();

        var opt = sampling ?? new ChatSamplingOptions();
        var cts = new CancellationTokenSource();
        string assistantId = Guid.NewGuid().ToString("N")[..10];
        List<object> apiMessages;
        bool conversationHasCjk;

        lock (_lock)
        {
            _activeCts = cts;
            _messages.Add(new ChatMessage(Guid.NewGuid().ToString("N")[..10], "user", userText.Trim(), "", 0, false, null));
            apiMessages = BuildApiMessages(systemPrompt, _messages);
            // only the user's own words decide: a CJK slip in an earlier answer must not unlock CJK for the rest of the chat
            conversationHasCjk = ContainsCjk(systemPrompt) || _messages.Any(m => m.Role == "user" && ContainsCjk(m.Content));
            _messages.Add(new ChatMessage(assistantId, "assistant", "", "", 0, true, null));
        }

        var contentSb = new StringBuilder();
        var reasoningSb = new StringBuilder();
        var pendingContent = new StringBuilder();
        var pendingReasoning = new StringBuilder();
        int chunks = 0;
        double lastServerTps = 0.0;
        Stopwatch? decodeSw = null;
        var flushSw = Stopwatch.StartNew();
        string? errMsg = null;

        void FlushPending(double currentTps)
        {
            if (pendingContent.Length == 0 && pendingReasoning.Length == 0) return;
            string? dc = pendingContent.Length > 0 ? pendingContent.ToString() : null;
            string? dr = pendingReasoning.Length > 0 ? pendingReasoning.ToString() : null;
            pendingContent.Clear();
            pendingReasoning.Clear();
            UpdateAssistantMessage(assistantId, contentSb.ToString(), reasoningSb.ToString(), currentTps, isStreaming: true, error: null);
            DeltaReceived?.Invoke(new ChatDeltaEvent(assistantId, dc, dr, currentTps, Done: false, Error: null));
            flushSw.Restart();
        }

        try
        {
            var payload = BuildRequestPayload(modelName, apiMessages, opt, conversationHasCjk);
            using var req = new HttpRequestMessage(HttpMethod.Post, $"http://127.0.0.1:{port}/v1/chat/completions")
            {
                Content = new StringContent(JsonSerializer.Serialize(payload), Encoding.UTF8, "application/json"),
            };

            using var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, cts.Token).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
            {
                string body = await resp.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false);
                throw new HttpRequestException($"Engine HTTP {(int)resp.StatusCode}: {body}");
            }

            await using var stream = await resp.Content.ReadAsStreamAsync(cts.Token).ConfigureAwait(false);
            using var reader = new StreamReader(stream, Encoding.UTF8);

            while (!cts.IsCancellationRequested)
            {
                string? line = await reader.ReadLineAsync(cts.Token).ConfigureAwait(false);
                if (line == null) break;

                foreach (var (content, reasoning, serverTps, done) in ParseSseLines(new[] { line }))
                {
                    if (done) goto finished;
                    if (serverTps is > 0.0) lastServerTps = serverTps.Value;
                    bool firstToken = decodeSw == null && (!string.IsNullOrEmpty(content) || !string.IsNullOrEmpty(reasoning));
                    if (firstToken) decodeSw = Stopwatch.StartNew();

                    if (!string.IsNullOrEmpty(content)) { contentSb.Append(content); pendingContent.Append(content); chunks++; }
                    if (!string.IsNullOrEmpty(reasoning)) { reasoningSb.Append(reasoning); pendingReasoning.Append(reasoning); chunks++; }

                    double fallbackTps = (decodeSw != null && decodeSw.Elapsed.TotalSeconds > 0.08 && chunks > 1)
                        ? Math.Round((chunks - 1) / decodeSw.Elapsed.TotalSeconds, 1)
                        : 0.0;
                    double tps = lastServerTps > 0.0 ? lastServerTps : fallbackTps;

                    // Client-side anti-loop circuit breaker (checked every 16 chunks when AntiLoop is enabled)
                    if (opt.AntiLoop && chunks >= 64 && (chunks & 15) == 0)
                    {
                        bool looped = (contentSb.Length >= 160 && DetectDegenerateLoop(contentSb.ToString()))
                                   || (contentSb.Length == 0 && reasoningSb.Length >= 320 && DetectDegenerateLoop(reasoningSb.ToString()));
                        if (looped)
                        {
                            errMsg = "Auto-stopped: repetition loop detected (adjust Temperature / Repeat Penalty or Anti-Loop in System).";
                            try { cts.Cancel(); } catch { }
                            goto finished;
                        }
                    }

                    // Batch UI IPC to ~20-25 Hz (45 ms) so rapid streaming never floods WinForms/WebView2 during window drag!
                    if (firstToken || flushSw.ElapsedMilliseconds >= 45)
                    {
                        FlushPending(tps);
                    }
                }
            }
        }
        catch (OperationCanceledException)
        {
            // Clean user stop
        }
        catch (Exception ex)
        {
            errMsg = ex.Message;
        }

    finished:
        decodeSw?.Stop();
        double finalFallback = (decodeSw != null && decodeSw.Elapsed.TotalSeconds > 0.05 && chunks > 1)
            ? Math.Round((chunks - 1) / decodeSw.Elapsed.TotalSeconds, 1)
            : 0.0;
        double finalTps = lastServerTps > 0.0 ? lastServerTps : finalFallback;
        FlushPending(finalTps);
        UpdateAssistantMessage(assistantId, contentSb.ToString(), reasoningSb.ToString(), finalTps, isStreaming: false, error: errMsg);
        lock (_lock)
        {
            if (_activeCts == cts) _activeCts = null;
        }
        cts.Dispose();
        DeltaReceived?.Invoke(new ChatDeltaEvent(assistantId, null, null, finalTps, Done: true, Error: errMsg));
    }

    public void Stop()
    {
        CancellationTokenSource? cts;
        lock (_lock)
        {
            cts = _activeCts;
            _activeCts = null;
        }
        try { cts?.Cancel(); } catch { }
    }

    public void Clear()
    {
        Stop();
        lock (_lock) _messages.Clear();
    }

    /// <summary>v9.0 Regenerate: drops the last question and everything after it, and returns the question to send again
    /// (null when the chat has none).</summary>
    public string? TakeLastUserTurn()
    {
        Stop();
        lock (_lock)
        {
            int ui = _messages.FindLastIndex(m => m.Role == "user");
            if (ui < 0) return null;
            string text = _messages[ui].Content;
            _messages.RemoveRange(ui, _messages.Count - ui);
            return text;
        }
    }

    private void UpdateAssistantMessage(string id, string content, string reasoning, double tps, bool isStreaming, string? error)
    {
        lock (_lock)
        {
            int idx = _messages.FindIndex(m => m.Id == id);
            if (idx >= 0)
            {
                _messages[idx] = _messages[idx] with
                {
                    Content = content,
                    Reasoning = reasoning,
                    TokPerSec = tps,
                    IsStreaming = isStreaming,
                    Error = error,
                };
            }
        }
    }

    private static List<object> BuildApiMessages(string systemPrompt, List<ChatMessage> history)
    {
        var list = new List<object>();
        if (!string.IsNullOrWhiteSpace(systemPrompt))
        {
            list.Add(new { role = "system", content = systemPrompt.Trim() });
        }
        foreach (var m in history)
        {
            if (m.Role is "user" or "assistant" && !string.IsNullOrEmpty(m.Content))
            {
                list.Add(new { role = m.Role, content = m.Content });
            }
        }
        return list;
    }

    public void Dispose()
    {
        Stop();
        _http.Dispose();
    }
}
