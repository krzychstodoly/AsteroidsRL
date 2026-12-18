using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

/// <summary>
/// Minimalny zapis JSON (bez alokacji obiektów pośrednich) na potrzeby mostu Python &lt;-&gt; Unity.
/// Użycie: BeginObject(); Key("a"); Value(1); EndObject(); ToString().
/// Przecinki wstawia sam.
/// </summary>
public class JsonWriter
{
    private readonly StringBuilder sb = new StringBuilder(4096);
    private readonly Stack<bool> first = new Stack<bool>();
    private bool afterKey;

    public void Clear()
    {
        sb.Clear();
        first.Clear();
        afterKey = false;
    }

    public override string ToString() => sb.ToString();

    private void Separator()
    {
        if (afterKey)
        {
            afterKey = false;
            return;
        }
        if (first.Count == 0) return;
        if (first.Peek())
        {
            first.Pop();
            first.Push(false);
        }
        else
        {
            sb.Append(',');
        }
    }

    public JsonWriter BeginObject() { Separator(); sb.Append('{'); first.Push(true); return this; }
    public JsonWriter EndObject() { sb.Append('}'); first.Pop(); return this; }
    public JsonWriter BeginArray() { Separator(); sb.Append('['); first.Push(true); return this; }
    public JsonWriter EndArray() { sb.Append(']'); first.Pop(); return this; }

    public JsonWriter Key(string key)
    {
        Separator();
        WriteString(key);
        sb.Append(':');
        afterKey = true;
        return this;
    }

    public JsonWriter Value(string v)
    {
        Separator();
        if (v == null) sb.Append("null");
        else WriteString(v);
        return this;
    }

    public JsonWriter Value(bool v) { Separator(); sb.Append(v ? "true" : "false"); return this; }
    public JsonWriter Value(int v) { Separator(); sb.Append(v.ToString(CultureInfo.InvariantCulture)); return this; }
    public JsonWriter Value(long v) { Separator(); sb.Append(v.ToString(CultureInfo.InvariantCulture)); return this; }

    public JsonWriter Value(float v)
    {
        Separator();
        AppendFloat(v);
        return this;
    }

    public JsonWriter Null() { Separator(); sb.Append("null"); return this; }

    public JsonWriter Array(float[] values, int count)
    {
        BeginArray();
        for (int i = 0; i < count; i++)
        {
            if (i > 0) sb.Append(',');
            AppendFloat(values[i]);
        }
        // elementy zapisane ręcznie - zaznacz, że tablica nie jest pusta
        if (count > 0) { first.Pop(); first.Push(false); }
        return EndArray();
    }

    public JsonWriter Array(string[] values)
    {
        BeginArray();
        foreach (string s in values) Value(s);
        return EndArray();
    }

    public JsonWriter Field(string key, string v) => Key(key).Value(v);
    public JsonWriter Field(string key, bool v) => Key(key).Value(v);
    public JsonWriter Field(string key, int v) => Key(key).Value(v);
    public JsonWriter Field(string key, float v) => Key(key).Value(v);

    private void AppendFloat(float v)
    {
        if (float.IsNaN(v) || float.IsInfinity(v))
        {
            sb.Append('0');
            return;
        }
        // 7 cyfr znaczących wystarcza dla float32
        sb.Append(v.ToString("G7", CultureInfo.InvariantCulture));
    }

    private void WriteString(string s)
    {
        sb.Append('"');
        foreach (char c in s)
        {
            switch (c)
            {
                case '"': sb.Append("\\\""); break;
                case '\\': sb.Append("\\\\"); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                default:
                    if (c < 0x20) sb.Append("\\u").Append(((int)c).ToString("x4"));
                    else sb.Append(c);
                    break;
            }
        }
        sb.Append('"');
    }
}

/// <summary>
/// Minimalny parser JSON. Wynik: Dictionary&lt;string, object&gt;, List&lt;object&gt;, string, double, bool albo null.
/// Wystarcza do odczytu komend z Pythona (są małe).
/// </summary>
public static class MiniJson
{
    public static object Parse(string json)
    {
        int i = 0;
        object v = ParseValue(json, ref i);
        SkipWs(json, ref i);
        if (i != json.Length) throw new FormatException($"Nadmiarowe znaki w JSON na pozycji {i}.");
        return v;
    }

    // ---------- Pomocnicze gettery ----------

    public static bool TryGet(Dictionary<string, object> d, string key, out object value)
    {
        value = null;
        return d != null && d.TryGetValue(key, out value) && value != null;
    }

    public static double GetNumber(Dictionary<string, object> d, string key, double fallback)
    {
        return TryGet(d, key, out object v) && v is double n ? n : fallback;
    }

    public static bool GetBool(Dictionary<string, object> d, string key, bool fallback)
    {
        return TryGet(d, key, out object v) && v is bool b ? b : fallback;
    }

    public static string GetString(Dictionary<string, object> d, string key, string fallback)
    {
        return TryGet(d, key, out object v) && v is string s ? s : fallback;
    }

    public static Dictionary<string, object> GetObject(Dictionary<string, object> d, string key)
    {
        return TryGet(d, key, out object v) ? v as Dictionary<string, object> : null;
    }

    // ---------- Parser ----------

    private static void SkipWs(string s, ref int i)
    {
        while (i < s.Length && char.IsWhiteSpace(s[i])) i++;
    }

    private static object ParseValue(string s, ref int i)
    {
        SkipWs(s, ref i);
        if (i >= s.Length) throw new FormatException("Nieoczekiwany koniec JSON.");

        char c = s[i];
        switch (c)
        {
            case '{': return ParseObject(s, ref i);
            case '[': return ParseArray(s, ref i);
            case '"': return ParseString(s, ref i);
            case 't': Expect(s, ref i, "true"); return true;
            case 'f': Expect(s, ref i, "false"); return false;
            case 'n': Expect(s, ref i, "null"); return null;
            default: return ParseNumber(s, ref i);
        }
    }

    private static void Expect(string s, ref int i, string word)
    {
        if (string.CompareOrdinal(s, i, word, 0, word.Length) != 0)
            throw new FormatException($"Oczekiwano '{word}' na pozycji {i}.");
        i += word.Length;
    }

    private static Dictionary<string, object> ParseObject(string s, ref int i)
    {
        var d = new Dictionary<string, object>();
        i++; // {
        SkipWs(s, ref i);
        if (i < s.Length && s[i] == '}') { i++; return d; }

        while (true)
        {
            SkipWs(s, ref i);
            if (i >= s.Length || s[i] != '"') throw new FormatException($"Oczekiwano klucza na pozycji {i}.");
            string key = ParseString(s, ref i);
            SkipWs(s, ref i);
            if (i >= s.Length || s[i] != ':') throw new FormatException($"Oczekiwano ':' na pozycji {i}.");
            i++;
            d[key] = ParseValue(s, ref i);
            SkipWs(s, ref i);
            if (i >= s.Length) throw new FormatException("Nieoczekiwany koniec obiektu.");
            if (s[i] == ',') { i++; continue; }
            if (s[i] == '}') { i++; return d; }
            throw new FormatException($"Oczekiwano ',' lub '}}' na pozycji {i}.");
        }
    }

    private static List<object> ParseArray(string s, ref int i)
    {
        var list = new List<object>();
        i++; // [
        SkipWs(s, ref i);
        if (i < s.Length && s[i] == ']') { i++; return list; }

        while (true)
        {
            list.Add(ParseValue(s, ref i));
            SkipWs(s, ref i);
            if (i >= s.Length) throw new FormatException("Nieoczekiwany koniec tablicy.");
            if (s[i] == ',') { i++; continue; }
            if (s[i] == ']') { i++; return list; }
            throw new FormatException($"Oczekiwano ',' lub ']' na pozycji {i}.");
        }
    }

    private static string ParseString(string s, ref int i)
    {
        var sb = new StringBuilder();
        i++; // "
        while (i < s.Length)
        {
            char c = s[i++];
            if (c == '"') return sb.ToString();
            if (c != '\\') { sb.Append(c); continue; }

            if (i >= s.Length) break;
            char e = s[i++];
            switch (e)
            {
                case '"': sb.Append('"'); break;
                case '\\': sb.Append('\\'); break;
                case '/': sb.Append('/'); break;
                case 'b': sb.Append('\b'); break;
                case 'f': sb.Append('\f'); break;
                case 'n': sb.Append('\n'); break;
                case 'r': sb.Append('\r'); break;
                case 't': sb.Append('\t'); break;
                case 'u':
                    if (i + 4 > s.Length) throw new FormatException("Ucięte \\u w JSON.");
                    sb.Append((char)Convert.ToInt32(s.Substring(i, 4), 16));
                    i += 4;
                    break;
                default: throw new FormatException($"Nieznana sekwencja \\{e}.");
            }
        }
        throw new FormatException("Niezamknięty string w JSON.");
    }

    private static double ParseNumber(string s, ref int i)
    {
        int start = i;
        while (i < s.Length && "+-0123456789.eE".IndexOf(s[i]) >= 0) i++;
        if (start == i) throw new FormatException($"Nieoczekiwany znak '{s[i]}' na pozycji {i}.");
        return double.Parse(s.Substring(start, i - start), NumberStyles.Float, CultureInfo.InvariantCulture);
    }
}
