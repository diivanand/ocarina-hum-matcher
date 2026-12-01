# ocarina-hum-matcher

By Diivanand Ramalingam

Hum, sing or whistle an *Ocarina of Time* song into your microphone. The `ocarina` command names the song, plays it back on an ocarina and draws a report of what it heard. It's the same idea as the Switch 2 remake's microphone feature, built from scratch with an FFT, a harmonic product spectrum and a little linear algebra.

![Example report: Zelda's Lullaby hummed an octave below the ocarina](docs/example-report.png)

**Contents:** [The algorithm](#the-algorithm) · [The algorithm, line by line](#the-algorithm-line-by-line) · [Quick start](#quick-start) · [Commands](#commands) · [Tips for humming](#tips-for-humming) · [The report](#the-report) · [The songs](#the-songs) · [Learn the math](#learn-the-math) · [Python API](#python-api) · [Development](#development)

Just want to try it? Jump to [Quick start](#quick-start).

## The algorithm

Recognition takes five short functions. `identify` cuts the recording into short frames, `pitch` finds each frame's pitch, `tuning` measures how sharp or flat the singer is, `notes` turns the frames into a melody, and `match` compares that melody with every song in every key. They're written below as pseudocode in the style of Dasgupta, Papadimitriou and Vazirani's *Algorithms*. The [next section](#the-algorithm-line-by-line) takes them line by line and links each line to the code that runs it.

Notation: notes are MIDI numbers. A4 (440 Hz) is 69, each semitone adds 1, and an octave adds 12. `r` is the sample rate, the number of audio samples per second (44,100 for CD quality). `none` marks a frame with no clear pitch, and it stays `none` through every later step.

```text
function identify(x)
Input:  a recording x[1 … n], sampled at r samples per second
Output: the song hummed in x, or none

x = x − mean(x)
x = x / max |x|
cut x into frames v[1 … T]: N = 0.04·r samples each, one every 0.01·r samples
for t = 1 to T:
    f[t] = pitch(v[t])                               (Hz)
    m[t] = 69 + 12·log₂(f[t] / 440)                  (Hz → semitones)
d = tuning(m)
for t = 1 to T:
    s[t] = round(m[t] − d)
p = notes(s)
return match(p)


function pitch(v)
Input:  a frame v[0 … N−1]
Output: its fundamental frequency f₀ in Hz, or none

if rms(v) < 0.02: return none
X = |FFT(Hann · v)|, zero-padded to M ≥ 4N points   (bin k is k·r/M Hz)
R = {k : 80 ≤ k·r/M ≤ 1200}                        (the bins in singing range)
C = {k ∈ R : X[k] ≥ 0.1 · max over j ∈ R of X[j]}
k = argmax over k ∈ C of X[k]·X[2k]·X[3k]
while a neighbour of k has a larger X, at most 8 times:
    k = that neighbour (the larger, if both are)
k = k + δ, where δ is the top of the parabola through
        (−1, log X[k−1]), (0, log X[k]), (1, log X[k+1])
f₀ = k·r/M
if 80 ≤ f₀ ≤ 1200: return f₀
else: return none


function tuning(m)
Input:  pitches m[1 … T] in semitones
Output: the singer's offset from standard (A440) tuning, in (−½, ½] semitones

z = the mean of e^(2πi·m[t]) over the pitched frames t
return angle(z) / 2π


function notes(s)
Input:  per-frame notes s[1 … T]
Output: the melody: the notes sung, in order

p = [ ]
rested = true
for each maximal run of equal values in s, left to right:
    if the run is none:
        if it lasts ≥ 3 frames: rested = true
    else if it lasts ≥ 8 frames:
        if rested or its note ≠ the last note of p: append its note to p
        rested = false
return p


function match(p)
Input:  a melody p[1 … n]; a songbook of 12 melodies, 5 to 8 notes each
Output: the song that p contains, or none

for each song s in the songbook with L = length(s) ≤ n:
    for i = 1 to n − L + 1:
        w = p[i … i+L−1]                             (a window of L sung notes)
        c = median(w − s)                            (the best key change)
        e[i] = mean |w − s − c|                      (mean semitone error)
    E[s] = min over i of e[i]
s* = the song with the smallest E[s]; ties go to the longer song
if E[s*] ≤ 0.5: return s*
else: return none
```

## The algorithm, line by line

Each part of the pseudocode is linked below to the code that runs it, nearly all in [`recognizer.py`](src/ocarina_hum_matcher/recognizer.py). One difference runs through the whole file: the code never loops over frames in Python. It stacks every frame into one matrix, one frame per row, and each NumPy call processes all the rows at once. So where the pseudocode says `for t = 1 to T`, the code passes `axis=1` (or `axis=-1`), meaning "along each row".

### `identify`: from samples to a song

[`analyze`](src/ocarina_hum_matcher/recognizer.py#L241-L262) runs everything up to `notes`, and [`match_song`](src/ocarina_hum_matcher/recognizer.py#L294-L301) is `match`. [`identify_song`](src/ocarina_hum_matcher/recognizer.py#L304-L311) chains them for a WAV file. The `ocarina` command calls `analyze` and then [`rank_songs`](src/ocarina_hum_matcher/recognizer.py#L272-L291) itself, so it can also show the runners-up.

A WAV file is read by [`load_wav`](src/ocarina_hum_matcher/recognizer.py#L99-L105). `scipy.io.wavfile.read` returns the sample rate and the raw samples: usually 16-bit integers, one column per channel. The code converts them to floats and averages the channels into mono. The integer scale doesn't matter, because the next step rescales everything.

**`x = x − mean(x)` and `x = x / max |x|`** happen in [`normalize`](src/ocarina_hum_matcher/recognizer.py#L108-L112):

```python
centred = signal - signal.mean() if signal.size else signal.copy()
peak = float(np.abs(centred).max(initial=0.0))
return centred / peak if peak > 0 else centred
```

Some microphones add a constant offset to every sample, a "DC offset" (energy at 0 Hz). Subtracting the mean removes it. Dividing by the peak makes the loudest sample ±1, so the silence threshold in `pitch` means "2% of your loudest moment" whether your mic is quiet or loud. The guards are for edge cases. `max(initial=0.0)` returns 0 for an empty recording instead of raising an error, and pure silence is returned as is rather than divided by zero.

**`cut x into frames v[1 … T]`** happens at the top of [`track_pitch`](src/ocarina_hum_matcher/recognizer.py#L141-L169):

```python
# 1,764 and 441 samples at 44.1 kHz
frame, hop = config.frame_length(sample_rate), config.hop_length(sample_rate)
frames = sliding_window_view(signal, frame)[::hop]
```

`sliding_window_view(x, N)` presents every run of N consecutive samples as the rows of a matrix: row j is `x[j : j+N]`. It's a *view*: NumPy reinterprets the same memory with different strides, so nothing is copied. `[::hop]` keeps every 441st row. The result is a T × N matrix with one 40 ms frame per row and a new frame every 10 ms. The frame sizes live in [`DetectorConfig`](src/ocarina_hum_matcher/recognizer.py#L37-L56), along with every other constant.

Why these sizes? A frame must hold a few periods of the lowest pitch to show that it repeats. At 80 Hz one period is 12.5 ms, so 40 ms holds three. The frame must also be short enough that the pitch barely changes inside it. Overlapping frames by 75% gives 100 pitch readings a second.

**`m[t] = 69 + 12·log₂(f[t] / 440)`** is [`hz_to_midi`](src/ocarina_hum_matcher/recognizer.py#L197-L200). We hear pitch on a log scale. Each semitone multiplies the frequency by 2^(1/12) ≈ 1.059, and an octave doubles it. Taking log₂ turns those ratios into equal steps: 12·log₂ counts semitones, and the 69 and 440 pin A4 at 440 Hz to MIDI note 69. So 220 Hz gives 57 (A3) and 261.6 Hz gives 60 (middle C). The code stores `none` as NaN ("not a number"), which passes through arithmetic unchanged. `np.errstate(...)` silences the warnings NumPy would print for NaN or zero inputs.

**`s[t] = round(m[t] − d)`** is one line of `analyze`:

```python
track = [None if np.isnan(m) else int(round(m - detune)) for m in midi]
```

It subtracts the singer's tuning offset `d` (see `tuning` below), then rounds to the nearest whole note. NaN becomes Python's `None` here because `notes` compares neighbouring frames with `==`, and NaN is never equal to anything, not even to NaN.

### `pitch`: the fundamental frequency of one frame

Some background first. A hum, a sung note or an ocarina note is a periodic wave: it repeats f₀ times a second. f₀ is the *fundamental frequency*, and it's what we hear as the pitch. Any periodic wave is a sum of sine waves at f₀, 2f₀, 3f₀, …, called its *harmonics* (this is the Fourier series). The harmonics' relative strengths are the *timbre*, which is why a hum and an ocarina playing the same note sound different. `pitch` finds f₀ by looking at the frame's *spectrum*: how strong each frequency is.

**`if rms(v) < 0.02: return none`** is the `voiced` line of `track_pitch`:

```python
voiced = np.sqrt(np.mean(frames**2, axis=1)) >= config.silence_rms
```

The RMS (root mean square) is a frame's typical amplitude. Below 2% of the recording's peak (about −34 dB), a frame counts as silence. The code computes a pitch for every frame anyway and discards the silent ones at the end, which is simpler with matrices than skipping rows.

**`X = |FFT(Hann · v)|, zero-padded to M ≥ 4N points`** is [`magnitude_spectrum`](src/ocarina_hum_matcher/recognizer.py#L115-L125):

```python
n_fft = fft.next_fast_len(n * zero_pad, real=True)  # 4 × 1,764 = 7,056, rounded up to 7,200
spectrum = np.abs(fft.rfft(frames * np.hanning(n), n=n_fft, axis=-1))
return spectrum, sample_rate / n_fft  # 6.125 Hz per bin at 44.1 kHz
```

Those three lines hold five ideas:

- **The DFT.** The discrete Fourier transform of a frame v, padded to length M, is X[k] = Σⱼ v[j]·e^(−2πi·jk/M) for k = 0 … M−1. Each X[k] is the dot product of the frame with a complex sinusoid that completes k cycles across the M points, a frequency of k·r/M Hz. Its magnitude |X[k]| says how much of that frequency the frame contains. In linear-algebra terms X = F·v, where the rows of the M × M matrix F are those sinusoids. The rows are orthogonal, so the DFT is a change of basis from "value at each moment" to "amount of each frequency". `np.abs` keeps the magnitudes and drops the phases (where each sinusoid starts), which don't matter for pitch.
- **The FFT.** The fast Fourier transform computes exactly the same X in about M·log₂M steps instead of M², by recursively splitting the sum into smaller DFTs. `scipy.fft` provides it.
- **`rfft`, the FFT for real input.** Audio samples are real numbers, and for real input X[M−k] is the complex conjugate of X[k], with the same magnitude. The top half of the spectrum mirrors the bottom half. `rfft` computes only bins 0 to M/2, from 0 Hz up to r/2 (the *Nyquist frequency*, the highest frequency r samples a second can represent). That's 3,601 bins for M = 7,200, in about half the time.
- **The Hann window.** The DFT treats the frame as one period of an endlessly repeating signal. Unless the frame happens to hold a whole number of cycles, there's a jump where its end wraps around to its start. That jump spreads energy into every bin (*spectral leakage*) and blurs the peaks. `np.hanning(n)` is a bell curve, 0.5 − 0.5·cos(2πj/(n−1)), that is zero at both ends. Multiplying the frame by it tapers the jump away. The price is slightly wider peaks: each spans 4 unpadded bins.
- **Zero padding** (`n=n_fft`). `rfft` appends zeros to each 1,764-sample frame to reach 7,200 points. This doesn't separate pitches that are closer together, since that's limited by the 40 ms of real audio. What it does is sample the same spectrum four times more finely, with a bin every 6.1 Hz instead of every 25 Hz, so peaks are easier to pin down. `next_fast_len` rounds exactly 4× (7,056 = 2⁴·3²·7²) up to 7,200 = 2⁵·3²·5², because FFTs run fastest when the length has only small prime factors.

**`R`, `C` and `k = argmax over k ∈ C of X[k]·X[2k]·X[3k]`** are [`harmonic_product`](src/ocarina_hum_matcher/recognizer.py#L128-L138):

```python
n_bins = spectrum.shape[-1] // harmonics  # 3,601 // 3 = 1,200
hps = spectrum[..., :n_bins].copy()
for h in range(2, harmonics + 1):
    hps *= spectrum[..., : h * n_bins : h]  # bins 0, h, 2h, …: the spectrum squeezed h times
```

Why not just take the loudest bin? The loudest harmonic often isn't the fundamental; in a hum the second harmonic is frequently stronger. You'd hum A3 and be told A4, an *octave error*. The *harmonic product spectrum* (HPS) instead asks which candidate f₀ has strong energy at f₀, 2f₀ and 3f₀ at once.

The slice `spectrum[..., :2*n_bins:2]` takes every second bin, so position k holds bin 2k: it's the spectrum squeezed by a factor of 2. Multiplying the spectrum by its 2× and 3× squeezed copies gives H[k] = X[k]·X[2k]·X[3k]:

- At the true f₀, all three factors land on harmonics.
- At f₀/2, an octave too low, X[k] is nearly zero because there's no energy below the fundamental.
- Between harmonics, at least one factor lands in a gap.
- At 2f₀, an octave too high, the factors are the 2nd, 4th and 6th harmonics. Those are usually weaker than the 1st, 2nd and 3rd, so f₀ still wins.

Panel 5 of the [report](#the-report) draws this for one frame. Three details in the code: `n_bins` stops at a third of the spectrum so that bin 3k stays inside the array. `...` (Ellipsis) means "all leading axes", so the function works on one spectrum or a whole matrix of them. And `.copy()` matters, because a slice is a view and the in-place `*=` would otherwise overwrite the spectrum itself.

Back in `track_pitch`, the sets R and C become masks:

```python
in_range = (freqs >= config.min_freq) & (freqs <= config.max_freq)  # R
loudest = spectrum[:, :n_bins][:, in_range].max(axis=1, keepdims=True)
strong = spectrum[:, :n_bins] >= config.fundamental_floor * loudest  # C is R and strong
bins = np.where(in_range & strong, hps, 0.0).argmax(axis=1)  # k
```

The range of 80 to 1,200 Hz covers everything from a low hum to a whistled D6. The 10% floor, C, is for whistling. A whistle is almost a pure sine with no harmonics, so X[2k] and X[3k] are tiny everywhere. Every product is then one peak times two near-zeros, and a subharmonic such as f₀/2 could win by chance. Requiring the candidate itself to reach 10% of the frame's loudest in-range bin rules those out.

The NumPy calls: `np.where(cond, a, b)` picks elementwise from `a` where `cond` is true and from `b` elsewhere, so masked bins become 0 and `argmax(axis=1)`, the column of each row's largest value, never picks them. `keepdims=True` keeps `loudest` as a T × 1 column. That lets it *broadcast*: NumPy stretches the column across each row when comparing it with the T × 1,200 spectrum.

**`while a neighbour of k has a larger X`** and **`k = k + δ`** are [`refine_peaks`](src/ocarina_hum_matcher/recognizer.py#L172-L194). The HPS peak can sit a bin or two off the top of the fundamental's own peak in X, because it multiplies three peaks whose bin positions don't line up perfectly. So the first step walks uphill in X:

```python
for _ in range(max_steps):  # 2 × zero_pad = 8
    bins = np.clip(bins, 1, last)
    left, here, right = (spectrum[rows, bins + d] for d in (-1, 0, 1))
    step = np.where(right > np.maximum(left, here), 1, np.where(left > here, -1, 0))
    if not step.any():
        break
    bins = bins + step
```

Every frame climbs at once. `spectrum[rows, bins + d]` picks one bin from each row (NumPy's *fancy indexing*). `step` is +1, −1 or 0 for each frame, and the loop ends when no frame moves. Eight steps reach the top from anywhere on a peak, because the Hann peak is ±2 unpadded bins wide, which is ±8 bins after 4× padding. `np.clip` keeps k−1 and k+1 inside the array.

The second step interpolates between bins. Bins are 6.1 Hz apart, but near 150 Hz neighbouring semitones are only 8.9 Hz apart, so snapping to a bin can be a third of a semitone off. Instead, fit a parabola through the log magnitudes a, b, c of the peak bin and its two neighbours, at positions −1, 0 and 1. Its top is at δ = ½(a − c)/(a − 2b + c):

```python
left, here, right = (np.log(spectrum[rows, bins + d] + 1e-12) for d in (-1, 0, 1))
curvature = left - 2 * here + right
offset = np.divide(
    0.5 * (left - right), curvature, out=np.zeros_like(curvature), where=curvature < 0
)
```

Why logs? On a log scale a windowed peak is very nearly a parabola: the log of a Gaussian is exactly one, and a Hann peak is close to a Gaussian. On test tones the refinement cuts the typical error from about 10 cents to 0.2 cents (a *cent* is 1/100 of a semitone). Adding `1e-12` avoids log(0). `np.divide(..., where=curvature < 0)` divides only where the three points bend downward like a real peak, and leaves δ = 0 elsewhere instead of dividing by zero.

**`f₀ = k·r/M`**, then the range check, ends `track_pitch`:

```python
f0 = refine_peaks(spectrum, bins, max_steps=2 * config.zero_pad) * bin_hz
pitched = voiced & (f0 >= config.min_freq) & (f0 <= config.max_freq)
return np.where(pitched, f0, np.nan)
```

Multiplying the fractional bin by the Hz per bin gives Hz. The climb can wander out of range; a click, for example, puts a peak near 0 Hz. So the range is checked again, and silent or out-of-range frames become NaN.

### `tuning`: how sharp or flat you are

`tuning` is [`estimate_detune`](src/ocarina_hum_matcher/recognizer.py#L203-L212):

```python
voiced = midi[~np.isnan(midi)]
return float(np.angle(np.mean(np.exp(2j * np.pi * voiced))) / (2 * np.pi))
```

Few people sing exactly in tune with A440. Sing everything 45 cents sharp, and your A is 69.45, which still rounds to 69. At 50 cents sharp, though, half your frames round up and half round down, and one note splits into two. So `tuning` estimates your overall offset d, and `identify` subtracts it before rounding.

The offset is the average fractional part of m, but fractional parts wrap around. 0.98 and 0.02 are only 0.04 apart, yet their plain average, 0.5, is the worst possible answer. The fix is a *circular mean*:

1. `np.exp(2j * np.pi * m)` places each pitch on the unit circle at angle 2π·m (`2j` is Python's 2i). Whole semitones go all the way round and drop out, since e^(2πi·n) = 1 for any integer n. Only the fractional part sets the angle, so 0.98 and 0.02 land side by side.
2. `np.mean` averages those points.
3. `np.angle` reads off the angle of the average, in (−π, π]. Dividing by 2π gives d in (−½, ½].

Frames sliding between notes point every which way and mostly cancel out. The many frames on steady notes agree, so they dominate. (If you know Fourier series: this is one Fourier coefficient of your pitch distribution.)

This corrects a steady offset, not drift. If you go flat by half a semitone over the course of a song, later notes can still round to the wrong neighbour.

### `notes`: from frames to a melody

`notes` is [`segment_notes`](src/ocarina_hum_matcher/recognizer.py#L215-L238):

```python
for value, run in groupby(track):
    length = sum(1 for _ in run)
    if value is None:
        rested = rested or length >= min_rest_frames
    elif length >= min_note_frames:
        if rested or spans[-1].midi != value:
            spans.append(Span(value, position, position + length))
        else:  # the same note resumed after a wobble
            spans[-1] = spans[-1]._replace(stop=position + length)
        rested = False
    position += length
```

`itertools.groupby` splits a sequence into runs of consecutive equal values. `[57, 57, 57, None, 62, 62]` becomes (57, three items), (None, one), (62, two). Unlike SQL's GROUP BY it groups only neighbours, which is exactly what a run is. Each run arrives as an iterator with no length, so `sum(1 for _ in run)` counts it.

Two rules turn runs into notes. With a frame every 10 ms:

- **A note lasts at least 8 frames (80 ms).** Shorter runs are the slides between notes and the wobbles in a voice. They're skipped without setting `rested`, so if your voice wobbles off a note and back, the note simply continues. `_replace` returns a copy of the immutable `Span` with a later `stop`.
- **The same note twice in a row needs a rest between.** Otherwise, how would A A differ from one long A? The rest must be 3 unpitched frames. A frame is unpitched only if it fits entirely inside the silence, so 3 of them take about 60 ms of real quiet: 40 ms for the first frame plus 10 ms for each of the next two.

Each `Span` keeps a note's first and last frame, which `analyze` turns into start and end times (`NoteEvent`) for the report.

### `match`: comparing melodies in any key

`match` is [`rank_songs`](src/ocarina_hum_matcher/recognizer.py#L272-L291) plus [`match_song`](src/ocarina_hum_matcher/recognizer.py#L294-L301). The songbook, [`songs.py`](src/ocarina_hum_matcher/songs.py), writes each song as note names ("B4 D5 A4 B4 D5 A4") and converts them to MIDI numbers with the ocarina's five-note scale: D4 = 62, F4 = 65, A4 = 69, B4 = 71, D5 = 74.

```python
played = np.asarray(notes, dtype=np.float64)
for name, melody in songbook.items():
    if len(played) < len(melody):
        continue
    diffs = sliding_window_view(played, len(melody)) - np.asarray(melody)
    offsets = np.median(diffs, axis=1)
    errors = np.abs(diffs - offsets[:, None]).mean(axis=1)
    best = int(errors.argmin())
    scored.append((float(errors[best]), -len(melody), name, best, float(offsets[best])))
return [SongMatch(name, error, start, shift) for error, _, name, start, shift in sorted(scored)]
```

**`w = p[i … i+L−1]`**: `sliding_window_view` again turns every run of L consecutive sung notes into a row of a matrix. Subtracting the song, a vector of length L, from every row at once is broadcasting. Because every window is tried, extra notes before or after the song don't matter.

**`c = median(w − s)`, the best key change.** Singing a melody in another key adds the same number of semitones to every note: w = s + c·(1, 1, …, 1). So the distance between a window and a song should ignore any such shift. It's the smallest mean |w − s − c| over all c.

For a sum of absolute values, the best c is the median of the differences w − s. Raise c by a little, and the error grows by that much for every difference below c and shrinks by that much for every one above it. So the error stops improving exactly when half the differences lie on each side. When L is even, `np.median` averages the two middle values, and anything between them is equally good.

The median also shrugs off a wrong note: one bad note barely moves it. The mean, which is the best key change for squared error, would be dragged toward it. `offsets[:, None]` turns the offsets into a column, one per window, so each row subtracts its own key change.

**`e[i] = mean |w − s − c|`** is measured in semitones. 0 is a perfect match, and one note off by a semitone in a six-note song gives 1/6 ≈ 0.17.

**`s*` and the 0.5 tolerance.** Python sorts tuples item by item, so songs rank by error, then by −L (on a tie the longer song comes first), then by name, which keeps results deterministic. `match_song` accepts the best song if its error is at most 0.5 semitones. The `ocarina` command reports, and plays, the closest song either way.

Why can't 0.5 confuse two songs? The distance obeys the triangle inequality, because key changes add up. If shifting by c₁ brings melody A within e₁ of B, and c₂ brings B within e₂ of C, then c₁ + c₂ brings A within e₁ + e₂ of C.

- Songs of the same length are at least 1.5 apart, so no window can be within 0.5 of two of them. That would put the two songs within 1.0 of each other.
- Songs of different lengths can come closer: Requiem is 1.17 from six notes of Bolero. That leaves exactly one ambiguous hum. Bolero with its seventh note sung as F4 instead of A4, in any key, is exactly 0.5 from both, and the tie goes to the longer Bolero.
- A brute-force search over every hum within 0.5 of any song finds no other case.

Looser tolerances fail: 1.5 accepted Zelda's Lullaby backwards, and 1.0 accepted Epona's Song backwards as Saria's Song.

### Around the algorithm

- **Listening live** ([`audio.record`](src/ocarina_hum_matcher/audio.py#L47-L86) and [`LiveView`](src/ocarina_hum_matcher/cli.py#L37-L82)). `sounddevice`, Python's binding to the PortAudio library, calls a callback on its own thread with each block of microphone samples. The callback puts a copy into a thread-safe `queue.Queue`, and the main thread collects them. About 10 times a second, the main thread hands the audio so far to `LiveView`, which draws the level meter and the latest frame's pitch. Every 0.5 s, `LiveView` also runs `analyze` and `match_song` on the whole recording, and the first match stops it, the way the game reacts as soon as you finish a tune. The full recording is then analyzed once more for the printout and the report.
- **Playing back** ([`synth.py`](src/ocarina_hum_matcher/synth.py)). Each note is a sum of sine waves at f₀, 2f₀, 3f₀, …, with fixed weights: (1, 0.12, 0.04) for the nearly pure ocarina and (1, 0.5, 0.25, 0.125) for the test hum. It fades in and out to avoid clicks. The phase is a running sum (`np.cumsum`) of the frequency, so the ocarina's vibrato bends the pitch smoothly. The tests and `ocarina synth` use the hum to make recordings whose answers are known.

### Cost, in plain words

- **Per frame:** the FFT of 7,200 points takes about N·log₂N ≈ 92 thousand operations. A direct DFT would need N² ≈ 52 million, about 560× more. The harmonic product and peak refinement are a few passes over 1,200 bins.
- **Per recording:** there are 100 frames per second, so work grows in step with length: twice the humming, twice the work. Five seconds is roughly 50 million operations, a few milliseconds in NumPy.
- **Matching:** 12 songs × each window × at most 8 notes is a few thousand operations, so it costs next to nothing.
- **Live mode** re-analyzes everything recorded so far every half second. Over a session that grows with the square of its length, but the 12-second cap keeps each check to a fraction of a second.

## Quick start

You need [uv](https://docs.astral.sh/uv/) (Python 3.10+ is fetched for you if missing).

```sh
cd ocarina-hum-matcher
uv sync
uv run ocarina listen --plot report.png
```

Hum one of the 12 songs. Recording stops as soon as a song is recognized; the tool then plays it back and saves the report.

```text
Listening for up to 12 s. Hum, sing or whistle a song (Ctrl+C stops).
   2.9s [██████····]  -24 dB    A3  +8¢   notes: B3 D4 A3 B3 D4 A3
Recorded 3.0 s at 48000 Hz.

Detected 6 notes: B3 D4 A3 B3 D4 A3   (tuning +8 cents)

Matched: Zelda's Lullaby  (avg error 0.00 semitones; you sang 12.0 semitones below the ocarina)
```

No microphone handy? Try the bundled recording, or make your own:

```sh
uv run ocarina identify examples/zeldas-lullaby-hum.wav --plot report.png
uv run ocarina synth storms storms.wav && uv run ocarina identify storms.wav --show
```

To install `ocarina` as a command you can run anywhere: `uv tool install .`

## Commands

| Command | What it does |
| --- | --- |
| `ocarina listen` | Records from the mic with a live level and pitch meter. Stops when a song matches (`--full` keeps recording) and plays it back; with no match it plays the closest song instead (`--no-play` skips playback). Options: `--seconds 12`, `--device N`, `--rate HZ`, `--save rec.wav`, `--plot report.png`, `--show`, `--tolerance 0.5`. |
| `ocarina identify FILE.wav` | The same analysis for a WAV file. Options: `--play`, `--plot`, `--show`, `--tolerance`. |
| `ocarina play SONG` | Plays a song on a synthesized ocarina; `--save out.wav` writes it instead. Fragments work: `storms`, `zelda`, `bolero`. |
| `ocarina songs` | Lists the songs and their notes. |
| `ocarina synth SONG OUT.wav` | Writes a test recording. Options: `--timbre hum` or `ocarina`, `--transpose -10`, `--noise 0.003`. |
| `ocarina devices` | Lists microphones; pass the index to `listen --device`. |
| `ocarina slides` | Opens an interactive 30-minute talk. It starts with a live demo, shows the [pseudocode](#the-algorithm), then spends 20 minutes on it line by line, building sound, the DFT, the FFT and the linear algebra from scratch (no signal-processing background needed), and ends back in the terminal. Demo slides have copyable commands. It's served from localhost, so the deck's in-browser mic demo works. Options: `--port 8000`, `--no-browser`. |

Exit codes: `0` a song matched, `1` no match, `2` an error (bad file, no audio device).

## Tips for humming

- About two notes a second works well. Leave a short gap, about 60 ms, between repeated notes, such as the A–A in Serenade of Water and Nocturne of Shadow; otherwise they merge into one note.
- Any key is fine, and so is being consistently sharp or flat: the matcher ignores key, and the tuning correction removes any steady offset. What hurts is drifting, since a slow slide of half a semitone over a song makes later notes round to the wrong neighbour.
- Humming, "doo", whistling and a real ocarina all work. Keep background noise low.
- Close but no match? Try `--tolerance 0.75`, and check the report to see which note went astray.

## The report

`--plot report.png` saves it; `--show` opens it in a window. It has five panels:

1. **Spectrogram** of your recording, with the detected pitch (blue dots) and notes (gold). Each note's harmonics show as a stack of evenly spaced lines.
2. **Your notes vs the matched song**, shifted into your key, so a wrong note stands out.
3. **Distance to every song**, the mean semitone error after the best key change, with the tolerance line.
4. **Average spectrum**: your mic input against the matched song played on an ocarina in your key. The peaks line up at the song's notes, and your voice adds harmonics the near-pure ocarina lacks.
5. **One frame's pitch decision**: the spectrum and the harmonic product, which peaks where f₀, 2f₀ and 3f₀ are all strong.

## The songs

The ocarina has five notes: D4, F4, A4, B4 and D5.

| Regular songs | Notes | Warp (temple) songs | Notes |
| --- | --- | --- | --- |
| Zelda's Lullaby | B4 D5 A4 B4 D5 A4 | Minuet of Forest | D4 D5 B4 A4 B4 A4 |
| Epona's Song | D5 B4 A4 D5 B4 A4 | Bolero of Fire | F4 D4 F4 D4 A4 F4 A4 F4 |
| Saria's Song | F4 A4 B4 F4 A4 B4 | Serenade of Water | D4 F4 A4 A4 B4 |
| Sun's Song | A4 F4 D5 A4 F4 D5 | Nocturne of Shadow | B4 A4 A4 D4 B4 A4 F4 |
| Song of Time | A4 D4 F4 A4 D4 F4 | Requiem of Spirit | D4 F4 D4 A4 F4 D4 |
| Song of Storms | D4 F4 D5 D4 F4 D5 | Prelude of Light | D5 A4 D5 A4 B4 D5 |

The Scarecrow's Song is left out because each player composes their own.

## Learn the math

[**The Mathematics of Humming a Song**](docs/ocarina-math-primer.pdf) is a 21-page primer that proves why every step above works. It assumes a first course in linear algebra and no signal processing. Its ten short lessons cover:

1. sampling and pitch
2. complex exponentials
3. the DFT as a change of basis
4. how `fft` lays out its output
5. shifts and circulant matrices
6. leakage and windows
7. the FFT
8. the harmonic product spectrum
9. the circular-mean tuning correction
10. key-invariant matching

Each lesson has definitions, proofs, worked examples, a box pointing at the code that implements it, and two or three exercises. Answers are in an appendix. It pairs with the slide deck (`ocarina slides`).

The LaTeX source is in `docs/primer/`. Rebuild it with:

```sh
cd docs/primer && latexmk -pdf -outdir=build primer.tex && cp build/primer.pdf ../ocarina-math-primer.pdf
```

## Python API

```python
from ocarina_hum_matcher import analyze, load_wav, rank_songs

signal, rate = load_wav("hum.wav")
analysis = analyze(signal, rate)
print(analysis.midi_notes)  # [59, 62, 57, 59, 62, 57]
best = rank_songs(analysis.midi_notes)[0]
print(best.name, best.error, best.transpose)  # Zelda's Lullaby 0.0 -12.0
```

`match_song(notes, tolerance, songbook)` accepts your own songbook, for example one that includes your Scarecrow's Song.

## Development

```sh
uv run pytest        # 31 tests: two per song, plus 7 for the CLI, including a simulated microphone
uv run mypy          # strict type checking
uv run ruff check && uv run ruff format --check
```

Each song's positive test hums it in another key, 40 cents sharp, and expects a match. Its negative test hums the same notes backwards and expects no match.

## Troubleshooting

- **"PortAudio library not found"** (Linux): `sudo apt install libportaudio2`. The macOS and Windows wheels bundle it.
- **macOS records silence:** allow your terminal app in System Settings › Privacy & Security › Microphone.
- **Wrong microphone:** run `ocarina devices`, then `ocarina listen --device 2`.
- **Not a WAV file:** `identify` reads WAV only. Convert other formats with `ffmpeg -i memo.m4a memo.wav`.
- **`--show` opens no window:** your matplotlib backend has no GUI. Use `--plot report.png` instead.

## Project layout

```text
ocarina-hum-matcher/
├── pyproject.toml           # uv project, `ocarina` entry point
├── uv.lock
├── src/ocarina_hum_matcher/
│   ├── songs.py             # scale, the 12 songs, note names
│   ├── recognizer.py        # pitch tracking, note segmentation, matching
│   ├── synth.py             # ocarina and hum synthesis, WAV writing
│   ├── audio.py             # microphone and speakers (sounddevice / PortAudio)
│   ├── plot.py              # the five-panel report (matplotlib)
│   ├── cli.py               # the `ocarina` command
│   └── slides/index.html    # the interactive slide deck
├── tests/
│   ├── test_songs.py        # 24 tests, two per song
│   └── test_cli.py          # commands, including `listen` with a fake mic
├── examples/zeldas-lullaby-hum.wav
└── docs/
    ├── example-report.png
    ├── ocarina-math-primer.pdf   # the math primer
    └── primer/primer.tex         # its LaTeX source
```

## License

[MIT](LICENCE.md) © 2026 Diivanand Ramalingam. You're free to use, copy, modify and redistribute this project, including the slides and the math primer, as long as you credit Diivanand Ramalingam and keep the copyright and license notice.

This is a fan project, not affiliated with or endorsed by Nintendo.
