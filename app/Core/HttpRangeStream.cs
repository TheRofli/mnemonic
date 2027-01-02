using System.Net;
using System.Net.Http.Headers;

namespace Mnemonic.App.Core;

/// <summary>
/// v9.8: the beginning of a file on a web server as a stream, fetched in pieces as it is read: enough to read a GGUF header
/// (the tokenizer and the tensor table, 5-25 MB) of a model of any size before it is downloaded. Reading past the limit throws.
/// </summary>
public sealed class HttpRangeStream : Stream
{
    private readonly HttpClient _http;
    private readonly string _url;
    private readonly long _length;
    private readonly long _limit;
    private readonly int _piece;
    private readonly CancellationToken _ct;
    private readonly MemoryStream _have = new();
    private long _pos;

    public HttpRangeStream(HttpClient http, string url, long length, CancellationToken ct, long limit = 48L << 20, int piece = 4 << 20)
    {
        _http = http;
        _url = url;
        _length = length;
        _limit = Math.Min(limit, length);
        _piece = piece;
        _ct = ct;
    }

    /// <summary>Bytes fetched so far.</summary>
    public long Fetched => _have.Length;

    private void Fill(long upTo)
    {
        if (upTo > _limit) throw new InvalidDataException($"The header is longer than {_limit >> 20} MB");
        while (_have.Length < upTo)
        {
            _ct.ThrowIfCancellationRequested();
            long from = _have.Length, to = Math.Min(_limit, Math.Max(upTo, from + _piece)) - 1;
            using var req = new HttpRequestMessage(HttpMethod.Get, _url);
            req.Headers.Range = new RangeHeaderValue(from, to);
            using var resp = _http.Send(req, HttpCompletionOption.ResponseHeadersRead, _ct);
            if (resp.StatusCode != HttpStatusCode.PartialContent && !(from == 0 && resp.IsSuccessStatusCode))
                throw new HttpRequestException($"HTTP {(int)resp.StatusCode} for a part of the file");
            using var body = resp.Content.ReadAsStream(_ct);
            var buf = new byte[1 << 16];
            long left = to - from + 1;
            _have.Position = from;
            while (left > 0)
            {
                _ct.ThrowIfCancellationRequested();
                int n = body.Read(buf, 0, (int)Math.Min(buf.Length, left));
                if (n <= 0) break;
                _have.Write(buf, 0, n);
                left -= n;
            }
            if (_have.Length == from) throw new EndOfStreamException();
        }
    }

    public override int Read(byte[] buffer, int offset, int count)
    {
        long want = Math.Min(_length, _pos + count);
        if (want <= _pos) return 0;
        Fill(want);
        _have.Position = _pos;
        int n = _have.Read(buffer, offset, (int)(want - _pos));
        _pos += n;
        return n;
    }

    public override long Seek(long offset, SeekOrigin origin) =>
        _pos = origin switch { SeekOrigin.Begin => offset, SeekOrigin.Current => _pos + offset, _ => _length + offset };

    public override bool CanRead => true;
    public override bool CanSeek => true;
    public override bool CanWrite => false;
    public override long Length => _length;
    public override long Position { get => _pos; set => _pos = value; }
    public override void Flush() { }
    public override void SetLength(long value) => throw new NotSupportedException();
    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
}
