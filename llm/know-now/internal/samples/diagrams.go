package samples

import (
	"bytes"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"strings"
)

// ArchitectureDiagramPNG renders a high-contrast system architecture block diagram
// for Kestrel-X4 so vision models can read each pipeline stage and connection.
func ArchitectureDiagramPNG() ([]byte, error) {
	const w, h = 1100, 340
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	bg := color.RGBA{R: 248, G: 250, B: 252, A: 255}
	fillRect(img, 0, 0, w, h, bg)

	titleColor := color.RGBA{R: 15, G: 23, B: 42, A: 255}
	drawText(img, 36, 26, 3, titleColor, "KESTREL-X4 OFFLINE PIPELINE ARCHITECTURE")
	drawText(img, 36, 62, 2, color.RGBA{R: 71, G: 85, B: 105, A: 255}, "TWO-STAGE IN-PROCESS GO EDGE TELEMETRY FLOW (ZERO CLOUD EGRESS)")

	type boxSpec struct {
		x      int
		fill   color.RGBA
		border color.RGBA
		lines  []string
	}
	boxes := []boxSpec{
		{
			x:      32,
			fill:   color.RGBA{R: 224, G: 242, B: 254, A: 255},
			border: color.RGBA{R: 2, G: 132, B: 199, A: 255},
			lines:  []string{"SENSORS /", "CAM FEEDS", "30 FPS"},
		},
		{
			x:      248,
			fill:   color.RGBA{R: 220, G: 252, B: 231, A: 255},
			border: color.RGBA{R: 22, G: 163, B: 74, A: 255},
			lines:  []string{"LITERT-GO", "GATE", "<12 MS"},
		},
		{
			x:      464,
			fill:   color.RGBA{R: 254, G: 243, B: 199, A: 255},
			border: color.RGBA{R: 217, G: 119, B: 6, A: 255},
			lines:  []string{"SQLITE +", "FTS5 STORE", "90D LOGS"},
		},
		{
			x:      680,
			fill:   color.RGBA{R: 237, G: 233, B: 254, A: 255},
			border: color.RGBA{R: 124, G: 58, B: 237, A: 255},
			lines:  []string{"GEMMA 4", "E4B VLM", "REASONER"},
		},
		{
			x:      896,
			fill:   color.RGBA{R: 254, G: 226, B: 226, A: 255},
			border: color.RGBA{R: 220, G: 38, B: 38, A: 255},
			lines:  []string{"ALERT /", "SCADA API", "SHA-256"},
		},
	}

	const boxY = 120
	const boxW = 172
	const boxH = 148
	ink := color.RGBA{R: 15, G: 23, B: 42, A: 255}
	arrowColor := color.RGBA{R: 51, G: 65, B: 85, A: 255}

	for i, b := range boxes {
		fillRect(img, b.x, boxY, boxW, boxH, b.fill)
		strokeRect(img, b.x, boxY, boxW, boxH, 3, b.border)
		for li, line := range b.lines {
			drawTextCentered(img, b.x, b.x+boxW, boxY+26+li*36, 2, ink, line)
		}
		if i < len(boxes)-1 {
			x1 := b.x + boxW + 4
			x2 := boxes[i+1].x - 6
			yMid := boxY + boxH/2
			drawRightArrow(img, x1, x2, yMid, arrowColor)
		}
	}

	drawText(img, 32, 296, 2, color.RGBA{R: 71, G: 85, B: 105, A: 255}, "AIRGAP_MODE=STRICT   |   EFFICIENTDET-LITE0 + YAMNET -> LOCAL RAG -> JSON TRIAGE")

	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// ThermalDiagramPNG renders a labeled thermal and power profile chart showing
// steady-state operating temperatures alongside the 85C throttling limit.
func ThermalDiagramPNG() ([]byte, error) {
	const w, h = 920, 440
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	bg := color.RGBA{R: 248, G: 250, B: 252, A: 255}
	fillRect(img, 0, 0, w, h, bg)

	ink := color.RGBA{R: 15, G: 23, B: 42, A: 255}
	muted := color.RGBA{R: 71, G: 85, B: 105, A: 255}
	drawText(img, 36, 24, 3, ink, "KESTREL-X4 POWER & THERMAL ENVELOPE")
	drawText(img, 36, 60, 2, muted, "SOC JUNCTION TEMPERATURE (C) AND POWER DRAW (W) BY WORKLOAD")

	const chartX = 240
	const chartW = 620
	const maxTemp = 100

	// Grid vertical ticks at 0, 25, 50, 75, 100 C.
	gridColor := color.RGBA{R: 203, G: 213, B: 225, A: 255}
	for _, temp := range []int{0, 25, 50, 75, 100} {
		x := chartX + (chartW*temp)/maxTemp
		fillRect(img, x, 106, 2, 250, gridColor)
	}

	type rowSpec struct {
		label string
		temp  int
		watts int
		fill  color.RGBA
	}
	rows := []rowSpec{
		{label: "IDLE (6W)", temp: 42, watts: 6, fill: color.RGBA{R: 56, G: 189, B: 248, A: 255}},
		{label: "CPU-ML (14W)", temp: 61, watts: 14, fill: color.RGBA{R: 34, G: 197, B: 94, A: 255}},
		{label: "GPU-VLM (24W)", temp: 74, watts: 24, fill: color.RGBA{R: 245, G: 158, B: 11, A: 255}},
	}

	for i, r := range rows {
		y := 126 + i*72
		drawText(img, 36, y+14, 2, ink, r.label)
		barW := (chartW * r.temp) / maxTemp
		fillRect(img, chartX, y, barW, 44, r.fill)
		strokeRect(img, chartX, y, barW, 44, 2, ink)
		valLabel := formatTempLabel(r.temp)
		drawText(img, chartX+barW+12, y+14, 2, ink, valLabel)
	}

	// Threshold lines: 78C warn, 85C throttle, 92C cutoff.
	warnX := chartX + (chartW*78)/maxTemp
	throttleX := chartX + (chartW*85)/maxTemp
	cutoffX := chartX + (chartW*92)/maxTemp

	drawDashedVLine(img, warnX, 104, 358, color.RGBA{R: 217, G: 119, B: 6, A: 255})
	fillRect(img, throttleX, 98, 4, 268, color.RGBA{R: 220, G: 38, B: 38, A: 255})
	drawDashedVLine(img, cutoffX, 104, 358, color.RGBA{R: 127, G: 29, B: 29, A: 255})

	drawText(img, warnX-42, 372, 2, color.RGBA{R: 180, G: 83, B: 9, A: 255}, "78C WARN")
	drawText(img, throttleX-48, 398, 2, color.RGBA{R: 220, G: 38, B: 38, A: 255}, "85C THROTTLE")
	drawText(img, cutoffX-28, 372, 2, color.RGBA{R: 127, G: 29, B: 29, A: 255}, "92C CUT")

	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func formatTempLabel(t int) string {
	tens := byte('0' + (t/10)%10)
	ones := byte('0' + t%10)
	if t >= 10 {
		return string([]byte{tens, ones, 'C'})
	}
	return string([]byte{ones, 'C'})
}

func fillRect(img *image.RGBA, x, y, w, h int, c color.RGBA) {
	rect := image.Rect(x, y, x+w, y+h)
	draw.Draw(img, rect, &image.Uniform{C: c}, image.Point{}, draw.Src)
}

func strokeRect(img *image.RGBA, x, y, w, h, thickness int, c color.RGBA) {
	fillRect(img, x, y, w, thickness, c)
	fillRect(img, x, y+h-thickness, w, thickness, c)
	fillRect(img, x, y, thickness, h, c)
	fillRect(img, x+w-thickness, y, thickness, h, c)
}

func drawDashedVLine(img *image.RGBA, x, y1, y2 int, c color.RGBA) {
	for y := y1; y < y2; y += 12 {
		seg := min(7, y2-y)
		fillRect(img, x, y, 3, seg, c)
	}
}

func drawRightArrow(img *image.RGBA, x1, x2, y int, c color.RGBA) {
	if x2 <= x1+10 {
		return
	}
	fillRect(img, x1, y-2, x2-x1-8, 5, c)
	for dy := -8; dy <= 8; dy++ {
		span := 9 - absInt(dy)
		fillRect(img, x2-span, y+dy, span, 1, c)
	}
}

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

func drawTextCentered(img *image.RGBA, x1, x2, y, scale int, c color.RGBA, text string) {
	tw := len(text) * 6 * scale
	x := max(x1+(x2-x1-tw)/2, x1+4)
	drawText(img, x, y, scale, c, text)
}

func drawText(img *image.RGBA, x, y, scale int, c color.RGBA, text string) {
	upper := strings.ToUpper(text)
	cx := x
	for i := range len(upper) {
		ch := upper[i]
		glyph, ok := font5x7[ch]
		if !ok {
			glyph = font5x7[' ']
		}
		for row := range 7 {
			bits := glyph[row]
			for col := range 5 {
				if (bits>>(4-col))&1 == 1 {
					fillRect(img, cx+col*scale, y+row*scale, scale, scale, c)
				}
			}
		}
		cx += 6 * scale
	}
}

// 5x7 uppercase ASCII bitmap font (each byte encodes 5 columns in bits 4..0).
var font5x7 = map[byte][7]uint8{
	' ': {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
	'A': {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11},
	'B': {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E},
	'C': {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E},
	'D': {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C},
	'E': {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F},
	'F': {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10},
	'G': {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F},
	'H': {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11},
	'I': {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E},
	'J': {0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C},
	'K': {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11},
	'L': {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F},
	'M': {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11},
	'N': {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11},
	'O': {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E},
	'P': {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10},
	'Q': {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D},
	'R': {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11},
	'S': {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E},
	'T': {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04},
	'U': {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E},
	'V': {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04},
	'W': {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11},
	'X': {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11},
	'Y': {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04},
	'Z': {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F},
	'0': {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E},
	'1': {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E},
	'2': {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F},
	'3': {0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E},
	'4': {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02},
	'5': {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E},
	'6': {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E},
	'7': {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08},
	'8': {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E},
	'9': {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C},
	'-': {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00},
	'+': {0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00},
	'/': {0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10},
	':': {0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00},
	'.': {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C},
	',': {0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08},
	'(': {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02},
	')': {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08},
	'=': {0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00},
	'<': {0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02},
	'>': {0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08},
	'&': {0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D},
	'_': {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F},
	'|': {0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04},
}
