using System.Diagnostics;
using System.Text;
using System.Text.Json;

namespace Mnemonic.App.Core;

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

    public static IEnumerable<(string? Content, string? Reasoning, bool Done)> ParseSseLines(IEnumerable<string> lines)
    {
        foreach (var raw in lines)
        {
            if (string.IsNullOrWhiteSpace(raw)) continue;
            string line = raw.Trim();
            if (!line.StartsWith("data:", StringComparison.Ordinal)) continue;
            string data = line[5..].Trim();
            if (data == "[DONE]")
            {
                yield return (null, null, true);
                yield break;
            }

            string? content = null;
            string? reasoning = null;
            bool parsedOk = false;
            try
            {
                using var doc = JsonDocument.Parse(data);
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
                yield return (content, reasoning, false);
            }
        }
    }

    public async Task SendAsync(string userText, string systemPrompt, int port, string modelName)
    {
        if (string.IsNullOrWhiteSpace(userText)) return;
        Stop();

        var cts = new CancellationTokenSource();
        string assistantId = Guid.NewGuid().ToString("N")[..10];
        List<object> apiMessages;

        lock (_lock)
        {
            _activeCts = cts;
            _messages.Add(new ChatMessage(Guid.NewGuid().ToString("N")[..10], "user", userText.Trim(), "", 0, false, null));
            apiMessages = BuildApiMessages(systemPrompt, _messages);
            _messages.Add(new ChatMessage(assistantId, "assistant", "", "", 0, true, null));
        }

        var contentSb = new StringBuilder();
        var reasoningSb = new StringBuilder();
        int chunks = 0;
        var sw = Stopwatch.StartNew();
        string? errMsg = null;

        try
        {
            var payload = new
            {
                model = string.IsNullOrWhiteSpace(modelName) ? "mnemonic" : modelName,
                messages = apiMessages,
                stream = true,
                temperature = 0.6,
            };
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

                foreach (var (content, reasoning, done) in ParseSseLines(new[] { line }))
                {
                    if (done) goto finished;
                    if (!string.IsNullOrEmpty(content)) { contentSb.Append(content); chunks++; }
                    if (!string.IsNullOrEmpty(reasoning)) { reasoningSb.Append(reasoning); chunks++; }
                    double tps = sw.Elapsed.TotalSeconds > 0.05 ? Math.Round(chunks / sw.Elapsed.TotalSeconds, 1) : 0.0;
                    UpdateAssistantMessage(assistantId, contentSb.ToString(), reasoningSb.ToString(), tps, isStreaming: true, error: null);
                    DeltaReceived?.Invoke(new ChatDeltaEvent(assistantId, content, reasoning, tps, Done: false, Error: null));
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
        sw.Stop();
        double finalTps = sw.Elapsed.TotalSeconds > 0.05 && chunks > 0 ? Math.Round(chunks / sw.Elapsed.TotalSeconds, 1) : 0.0;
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
