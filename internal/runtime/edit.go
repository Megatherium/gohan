package runtime

import (
	"encoding/base64"
	"fmt"
	"strings"
)

const imageTokensEst = 1500 // a rough per-image figure for the display's estimate (not billed, not sent)

var (
	imageTypes = map[string]bool{"input_image": true, "image": true, "image_url": true} // the three APIs' names
	textTypes  = map[string]bool{"text": true, "input_text": true, "output_text": true}
)

const viewLabelChars = 400 // text a model may add beside the images it views ("[screenshot of ...]")

// ImageMime sniffs a supported image MIME from the leading bytes, or "" when the payload is not one. The extension
// is not evidence: a .png that is an HTML error page would be rejected by the API for the whole request.
func ImageMime(data []byte) string {
	switch {
	case len(data) >= 8 && string(data[:8]) == "\x89PNG\r\n\x1a\n":
		return "image/png"
	case len(data) >= 3 && string(data[:3]) == "\xff\xd8\xff":
		return "image/jpeg"
	case len(data) >= 6 && (string(data[:6]) == "GIF87a" || string(data[:6]) == "GIF89a"):
		return "image/gif"
	case len(data) >= 12 && string(data[:4]) == "RIFF" && string(data[8:12]) == "WEBP":
		return "image/webp"
	}
	return ""
}

// ImagePart builds an input_image part for data, or nil when it is not a png/jpeg/gif/webp image.
func ImagePart(data []byte) map[string]any {
	mime := ImageMime(data)
	if mime == "" {
		return nil
	}
	return map[string]any{"type": "input_image",
		"image_url": "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(data), "detail": "auto"}
}

// TextSize is (JSON characters without image data, number of images) of transcript items. An image is hundreds of
// KB of base64 but only a thousand or two tokens, so a context estimate scaled by bytes must leave images out.
func TextSize(value any) (int, int) {
	images := 0
	var strip func(v any) any
	strip = func(v any) any {
		switch t := v.(type) {
		case map[string]any:
			if imageTypes[str(t["type"])] {
				images++
				return map[string]any{"type": t["type"]}
			}
			out := make(map[string]any, len(t))
			for k, x := range t {
				out[k] = strip(x)
			}
			return out
		case []any:
			out := make([]any, len(t))
			for i, x := range t {
				out[i] = strip(x)
			}
			return out
		}
		return v
	}
	items := make([]any, len(mapsToAny(nil)))
	_ = items
	return len(joinJSON(strip(anyList(value)))), images
}

// anyList normalizes []map[string]any / []any / nil into []any.
func anyList(value any) any {
	switch t := value.(type) {
	case []map[string]any:
		return mapsToAny(t)
	default:
		return value
	}
}

// EstimateTokens is the context after an edit, from the context before it (t0 tokens): text scaled by its size,
// images counted. Returns (estimate or nil, images before, images after).
func EstimateTokens(t0 int, before, after []map[string]any) (*int, int, int) {
	bChars, bi := TextSize(before)
	aChars, ai := TextSize(after)
	if t0 == 0 || bChars == 0 {
		return nil, bi, ai
	}
	text := max(t0-bi*imageTokensEst, 0)
	est := int(float64(text)*float64(aChars)/float64(bChars) + float64(ai*imageTokensEst))
	return &est, bi, ai
}

// imagePayload is an image part's data (a data: URL, base64, or a URL), whichever of the three formats it is in.
func imagePayload(part map[string]any) string {
	if str(part["type"]) == "image" {
		src := asMap(part["source"])
		if src == nil {
			return ""
		}
		return orDefault(str(src["data"]), str(src["url"]))
	}
	if url := asMap(part["image_url"]); url != nil {
		return str(url["url"])
	}
	return str(part["image_url"])
}

// ImageSize is {"kb": size, "w": width, "h": height} of a base64 image (width and height when the header gives them).
func ImageSize(payload string) map[string]int {
	b64 := payload
	if strings.HasPrefix(payload, "data:") {
		if i := strings.Index(payload, "base64,"); i >= 0 {
			b64 = payload[i+len("base64,"):]
		}
	}
	out := map[string]int{"kb": len(b64) * 3 / 4 / 1024}
	head, err := base64.StdEncoding.DecodeString(padBase64(clip(b64, 87_384)))
	if err != nil {
		return out
	}
	switch {
	case len(head) >= 24 && string(head[:8]) == "\x89PNG\r\n\x1a\n":
		out["w"], out["h"] = be32(head[16:20]), be32(head[20:24])
	case len(head) >= 10 && (string(head[:6]) == "GIF87a" || string(head[:6]) == "GIF89a"):
		out["w"], out["h"] = le16(head[6:8]), le16(head[8:10])
	case len(head) >= 3 && string(head[:3]) == "\xff\xd8\xff":
		i := 2
		for i+9 < len(head) && head[i] == 0xFF {
			marker, length := head[i+1], int(be16(head[i+2:i+4]))
			if 0xC0 <= marker && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC {
				out["h"], out["w"] = be16(head[i+5:i+7]), be16(head[i+7:i+9])
				break
			}
			i += 2 + length
		}
	}
	return out
}

func padBase64(s string) string { return s + strings.Repeat("=", (4-len(s)%4)%4) }
func be16(b []byte) int         { return int(b[0])<<8 | int(b[1]) }
func le16(b []byte) int         { return int(b[0]) | int(b[1])<<8 }
func be32(b []byte) int         { return be16(b[:2])<<16 | be16(b[2:]) }

type editToken struct{ kind, value string }

// editTokens flattens a transcript for comparing two versions of it: ("t", text), ("i", image data), ("u", a user
// message's own fields) and ("o", anything else's own fields). A string content and a list of one text block are the
// same text, so turning one into the other is not a change.
func editTokens(value any, out *[]editToken) {
	switch t := value.(type) {
	case string:
		*out = append(*out, editToken{"t", t})
	case []map[string]any:
		for _, v := range t {
			editTokens(v, out)
		}
	case []any:
		for _, v := range t {
			editTokens(v, out)
		}
	case map[string]any:
		if imageTypes[str(t["type"])] {
			*out = append(*out, editToken{"i", imagePayload(t)})
		} else if textTypes[str(t["type"])] {
			if s, ok := t["text"].(string); ok && !has(t, "content") {
				*out = append(*out, editToken{"t", s})
			} else {
				editOwn(t, out)
			}
		} else if t == nil {
			return
		} else {
			editOwn(t, out)
		}
	}
}

func editOwn(t map[string]any, out *[]editToken) {
	own := map[string]any{}
	for k, v := range t {
		if k != "content" {
			own[k] = v
		}
	}
	kind := "o"
	if str(own["role"]) == "user" && !has(own, "type") || str(own["type"]) == "message" {
		kind = "u"
	}
	if str(own["role"]) == "user" && (str(own["type"]) == "" || str(own["type"]) == "message") {
		kind = "u"
	} else {
		kind = "o"
	}
	*out = append(*out, editToken{kind, sortedJSON(own)})
	editTokens(t["content"], out)
}

// viewedImages: when an edit only puts images into the transcript, the way the prompt tells the model to view one,
// the new images' sizes; nil when it changed anything else. Short labels beside the images, a user message holding
// them, and images taken out at the same time (swapping a screenshot for a newer one) still count as viewing.
func viewedImages(before, after []map[string]any) any {
	var a, b []editToken
	editTokens(before, &a)
	editTokens(after, &b)
	had := map[string]bool{}
	for _, t := range a {
		if t.kind == "i" {
			had[t.value] = true
		}
	}
	var added []string
	for _, t := range b {
		if t.kind == "i" && !had[t.value] {
			added = append(added, t.value)
		}
	}
	if len(added) == 0 {
		return nil
	}
	var a2, b2 []editToken
	for _, t := range a {
		if t.kind != "i" {
			a2 = append(a2, t)
		}
	}
	for _, t := range b {
		if t.kind != "i" {
			b2 = append(b2, t)
		}
	}
	i, label := 0, 0
	for _, t := range b2 {
		if i < len(a2) && t == a2[i] {
			i++
		} else if t.kind == "t" {
			label += len(t.value)
		} else if t.kind != "u" {
			return nil
		}
	}
	if i < len(a2) || label > viewLabelChars {
		return nil
	}
	out := []map[string]int{}
	for _, d := range added {
		out = append(out, ImageSize(d))
	}
	return out
}

// sortedJSON marshals a map with sorted keys (Go maps already marshal sorted).
func sortedJSON(m map[string]any) string { return joinJSON(m) }

// TruncateMiddle cuts the middle out of a long tool output, saying where the full text is.
func TruncateMiddle(text string, limit int, fullPath string) string {
	if limit <= 0 || len(text) <= limit {
		return text
	}
	head := limit / 2
	tail := limit - head
	removed := len(text) - head - tail
	where := ""
	if fullPath != "" {
		where = "; full output: " + fullPath
	}
	return text[:head] + fmt.Sprintf("\n…[%d chars truncated%s]…\n", removed, where) + text[len(text)-tail:]
}

// StripImageParts replaces every input_image part in items with a short text stand-in; returns how many.
func StripImageParts(items []map[string]any) int {
	removed := 0
	for _, it := range items {
		content, ok := it["content"].([]any)
		if !ok {
			continue
		}
		kept := make([]any, 0, len(content))
		for _, part := range content {
			if pm := asMap(part); pm != nil && str(pm["type"]) == "input_image" {
				removed++
				kept = append(kept, map[string]any{"type": "input_text",
					"text": "[harness] an attached image was removed because the API rejected it as invalid image data]"})
			} else {
				kept = append(kept, part)
			}
		}
		it["content"] = kept
	}
	return removed
}

// StripReasoningItems removes every reasoning item from items in place; returns how many were removed.
func StripReasoningItems(items *[]map[string]any) int {
	kept := make([]map[string]any, 0, len(*items))
	for _, it := range *items {
		if str(it["type"]) != "reasoning" {
			kept = append(kept, it)
		}
	}
	removed := len(*items) - len(kept)
	*items = kept
	return removed
}
