# Engineering, Design & Motion Standards (`AGENTS.md`)

Run as the default Agent. Follow these project-agnostic standards distilled from the workspace skill library across every project. Read the matching skill file in `.agents/skills/` only when deep step-by-step templates or verification scripts are needed.

---

## 1. Core Principles & Restraint

- **Simplicity & Craft**: Strip the unnecessary so core purpose shines. Every spacing, timing, alignment, and hierarchy decision must be intentional.
- **No Custom Agents**: Operate with the default Agent using these rules and on-demand skills—never spin up custom agents unless explicitly asked.
- **Cheapest Tool That Works**: Prefer plain CSS transitions -> CSS `@starting-style` -> CSS keyframe animations -> WAAPI (`element.animate()`) -> Motion (`motion/react`) for springs, layout animations, exit animations, or gestures. Never install a motion library for a simple hover or fade.
- **Pick Proven Libraries Over Hand-Rolling**: Check `package.json` first, then reach for focused primitives:
  - **UI & Forms**: `base-ui` (accessible dialogs/popovers/menus), `cmdk` (`⌘K` palettes), `sonner` (toasts), `vaul` (drawers/sheets), `input-otp`, `leva`.
  - **Motion & Data**: `motion`, `number-flow` (animated numbers), `torph` (animated text), `recharts` (charts) / `liveline` (streaming charts), `dnd-kit`, `virtuoso` (1,000+ row lists).
  - **State & Styling**: `zustand`, `clsx` + `cva`, `next-themes`.

---

## 2. Web Design, Layout & Copy Craft (`design-taste-frontend`, `apple-design`)

- **First Screen & Rhythm**:
  - Hero occupies the first viewport alone (`100svh` on marketing pages; `100dvh` for app shells). Primary headline, sub-line, visual, and CTA sit cleanly above the fold.
  - Keep equal left/right content margins via one shared container wrapper.
  - Prefer one clear idea per section; avoid half-empty sections, floating popups, unsolicited chat bubbles, or decorative divider clutter.
- **Visuals & Brand Discipline**:
  - Use real photography cleanly inside aspect-matched frames (`object-cover`) with **zero captions or text overlaid on raw photos**.
  - Use real full-colour product/brand icons—never hand-drawn SVG look-alikes.
  - Reserve 3D/shaders/scenes strictly for technical, software, or gaming contexts; local businesses, products, and services lead with photography and clean typography.
  - **Never use violet or lavender** as a default accent, ground, gradient, or tint unless the client's brand explicitly requires it.
  - Never invent quotes, reviews, metrics, awards, or customer logos.
- **Typography**:
  - Size-specific tracking: tighten display headings (`letter-spacing: -0.02em`, `line-height: 1.0–1.1`), keep body near `0` tracking (`line-height: 1.5`), and use `font-variant-numeric: tabular-nums` on numbers, counters, prices, and tables.
  - Scale layout spacing in `rem`/`em` so user font-size settings never break boxes.
- **Plain, Concrete Copy**:
  - **H1**: Name the category + buyer/location in plain words (2–8 words) with one hard fact (number, place, price, or date) visible on the first screen.
  - **Headings**: Name real things with a noun—avoid vague poetic slogans, bare commands, or run-on fragments.
  - **Buttons**: Verb + object (1–5 words, e.g., *Book a table*, *Start trial*, *Download report*); never *"Learn more"*, *"Click here"*, or *"Explore"*.
- **Translucent Chrome & Depth (when using glass/blur)**:
  - Use `backdrop-filter: blur(20px) saturate(180%)` with semi-transparent fills and a bright 1px top edge highlight (`rgba(255,255,255,0.4)`). Never stack two light translucent layers on each other, and increase text weight/contrast over blurred surfaces.

---

## 3. Motion & Interaction Rules (`emil-design-eng`, `animate`, `choreograph`, `review-animations`)

### The Gate (Answer Before Animating)
1. **Frequency Check**:
   - **100+ times/day or keyboard-triggered** (shortcuts, command palettes, tab switches, core app nav): **No animation. Ever.**
   - **Tens of times/day** (hover states, list selection, frequent toggles): **Near-imperceptible (`<= 150ms`) or none.**
   - **Occasional** (modals, drawers, toasts, dropdowns): **Standard UI animation.**
   - **Rare / first-time** (onboarding, empty states, success moments): **Delight budget.**
2. **Purpose Check**: Must serve **feedback**, **spatial consistency**, **state indication**, **preventing a jarring change**, **explanation** (marketing/onboarding), or **delight** (rare tier only). Never animate functional data just for style, and never add `whileInView` fade-ins to every section on a page.

### Tokens, Easing & Timing
```css
:root {
  --ease-out: cubic-bezier(0.23, 1, 0.32, 1);        /* entrances, exits, feedback */
  --ease-in-out: cubic-bezier(0.77, 0, 0.175, 1);    /* on-screen movement / morphs */
  --ease-drawer: cubic-bezier(0.32, 0.72, 0, 1);     /* edge sheets & drawers */
}
```
- **Never use `ease-in` on UI**—it delays the start where the user is watching.
- **Never write `transition: all`**—always list explicit properties (`transition: transform 160ms var(--ease-out)`).
- **Duration Budgets**:
  - Button press (`:active` / `pointerdown`): `100–160ms` (`transform: scale(0.97)`)
  - Tooltips & small popovers: `125–200ms` (skip delay & duration on subsequent adjacent tooltips via `[data-instant]`)
  - Dropdowns & selects: `150–250ms`
  - **UI animations stay `< 300ms`** (exceptions: modals/drawers/sheets `200–500ms`, toasts `400ms ease`). Exits should be faster than or match entrances (`enter 250ms`, `exit 200ms`).
- **Asymmetric Deliberate Timing**: Slow on deliberate user holds (e.g., hold-to-confirm `clip-path: inset(0 100% 0 0)` -> `inset(0 0 0 0)` over `2s linear`), fast on cancel/release (`200ms var(--ease-out)`).

### Physicality, Origins & Interruptibility
- **Never animate from `scale(0)`**—start entrances from `scale(0.95–0.97)` with `opacity: 0`.
- **Origin-Aware Popovers**: Scale popovers, dropdowns, and tooltips from their trigger (`transform-origin: var(--transform-origin)`), **never `center`**. Modals are exempt and remain centered.
- **Interruptibility**: Use CSS transitions or springs for rapidly triggered/toggleable UI (toasts, drawers, tabs)—never `@keyframes`, which restart from zero on interruption.
- **Symmetric Paths**: Elements dismiss along the same edge/axis they entered from.
- **Blur Masking**: When crossfading two distinct states feels jarring, blend with subtle `filter: blur(2px)` (`< 20px` max, especially for Safari).
- **CSS `@starting-style`**: Prefer `@starting-style` for JS-free mount transitions where supported.

### Choreography (`choreograph`)
- **Cast Roles**: Assign **Lead** (moves first/furthest), **Support** (follows closely with smaller motion), **Decoration** (fade only), and **Static** (containers).
- **One Entrance Per Container**: Never animate a container's entrance *and* stagger its children.
- **Non-Uniform Stagger**: Keep UI staggers `30–80ms` per item (total `<= 300ms`, capping long lists). Vary timing/displacement rather than using robotic uniform delays. Never block pointer interaction during entrance animations.
- **Layout Removals & Swaps**: Use `AnimatePresence mode="popLayout"` (or `position: absolute` on exit) so exiting elements leave layout immediately while siblings close the gap.

---

## 4. Gestures & Animation Performance (`gestures`, `animation-performance`)

- **Two-Phase Gestures**:
  - **Track Phase (pointer down)**: Map 1:1 to pointer via `useMotionValue` or direct `element.style.transform` + `setPointerCapture`. Zero easing, zero springs, zero React `setState` per move. Use rubber-banding (`dragElastic ~ 0.2`) at boundaries instead of hard stops.
  - **Release Phase (pointer up)**: Hand off release velocity to a spring (`{ type: 'spring', duration: 0.4–0.5, bounce: 0 }` by default; `bounce: 0.1–0.3` only after momentum/flicks). Dismiss on distance threshold **or** velocity (`Math.abs(distance) / elapsedMs > 0.11`). Project flick landing points with `current + (v / 1000) * d / (1 - d)` (`d ~ 0.998`).
  - Derive linked overlay opacity/scale from the same drag motion value (`useTransform`).
- **Frame Budget (8ms for 120Hz / 16.7ms for 60Hz)**:
  - Animate **composite-only properties (`transform`, `opacity`)**. `clip-path` and measured-height accordions are the only documented exceptions. Never animate `width`, `height`, `margin`, `padding`, `top`, `left`, or `box-shadow` (use `filter: drop-shadow()` if needed and profile).
  - Never update an inherited CSS custom property on a parent during drag/animation—write `transform` directly on the target node to avoid full-subtree style recalculation.
  - Use CSS/WAAPI for motion running during page load/hydration; in Motion `< 14.2`, use full `transform` strings when main-thread load matters.
  - Add `will-change: transform` only after observing a real 1px shift or dropped frame—never globally on `*`.

---

## 5. Mobile-Native Web Floor & Accessibility (`mobile-native`)

Ship this baseline on every web project:
```html
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover, interactive-widget=resizes-content" />
<meta name="theme-color" media="(prefers-color-scheme: light)" content="#ffffff" />
<meta name="theme-color" media="(prefers-color-scheme: dark)" content="#0a0a0a" />
```
```css
html {
  -webkit-tap-highlight-color: transparent;
  -webkit-text-size-adjust: 100%;
  overscroll-behavior: none; /* use `contain` on inner scroll containers */
}
input, textarea, select { font-size: 16px; } /* prevents iOS focus zoom; never disable user zoom */
button, a, [role="button"] { touch-action: manipulation; }
button, [role="button"], .tab, .chip {
  user-select: none;
  -webkit-user-select: none;
  -webkit-touch-callout: none;
}
@media (hover: hover) and (pointer: fine) { /* ALL :hover rules live here */ }
```
- **Viewport Units**: `100svh` for hero/first-screen sections; `100dvh` for app shells/drawers; never `100vh`.
- **Safe Areas**: Pad fixed headers/sheets/bottom bars with `env(safe-area-inset-top)` / `env(safe-area-inset-bottom)`.
- **Touch Surfaces**: Set `touch-action: pan-y` on horizontal carousels (or use CSS `scroll-snap-type: x mandatory`), `pan-x` on vertical sheet handles, and `>= 44x44px` hit targets.
- **Reduced Motion & Contrast**: Honor `prefers-reduced-motion: reduce` (keep short opacity/color transitions that aid comprehension; drop transforms, springs, and parallax), `prefers-reduced-transparency: reduce` (solidify translucent layers), and `prefers-contrast: more`. Test touch & keyboard interactions on real hardware, not just desktop emulation.

---

## 6. Toast Notifications (`ask-sonner`)

- Mount **one** `<Toaster />` at the application root (with `id` targeting only if multiple toasters are truly required).
- Trigger `toast()` from client event handlers/callbacks (never during render or unguarded effects). Use `toast.promise()` or `{ id }` updates for loading -> success/error flows, `richColors`, and `theme="system"` (or your theme provider's `resolvedTheme`).
- Prefer `toast.custom()` headless rendering when custom design-system styling exceeds minor `toastOptions` tweaks.

---

## 7. Resilience & Worst-Case UI Rules (`break-ui`, `prototype`, `learn-taste`)

Build every component to survive realistic worst-case data on the first pass:
- **Flex & Grid Overflow**: Add `min-width: 0` (`minmax(0, 1fr)` in grid) on text columns, `flex-shrink: 0` on avatars, icons, badges (`white-space: nowrap`), and trailing actions, and `overflow-wrap: anywhere` (never `word-break: break-all`) on emails/URLs.
- **Alignment & Truncation**: Top-align (`items-start`) rows whose text can wrap to multiple lines. Never truncate numbers, prices, or dates; pair truncated labels with full-text access (`title`/tooltip/detail).
- **Formatting & Guards**: Use `Intl.PluralRules` for counts (`1 member` vs `2 members`), `Intl.NumberFormat` with null guards, `Intl.Segmenter` for initials, `object-fit: cover` + fallback on images, and zero unescaped raw HTML injection.
- **Workflows**: When a design direction is unsettled, build 3–5 genuinely divergent variants (different layout/density/interaction axis) behind an instant keyboard-accessible switcher before committing. Record recurring user taste corrections as explicit token/lint rules with their `why`.

---

## 8. React Native / Expo & Modern Swift (`animate-expo`, `write-swift`)

- **Expo / React Native**:
  - No hover—put affordances in press/position. Keep animations on the UI runtime with Reanimated (`react-native-reanimated` + `react-native-worklets`, `npx expo install` for SDK matching).
  - Use Reanimated CSS transitions/animations for discrete toggles and `useSharedValue` + `Gesture` + `useAnimatedStyle` (using `.get()`/`.set()`, never `.value` or React `setState` / `scheduleOnRN` inside `onUpdate`) for continuous gestures. Add `'worklet'` to helper functions.
  - Never animate `width`/`height`/`margin`/`padding`/`elevation`/`BlurView` intensity; use `transform`, `opacity`, or pre-shadowed layers. Use native primitives (`presentation: 'formSheet'`, `NativeTabs`, `RefreshControl`, `react-native-keyboard-controller`). Tab switches use `animation: 'none'`. Verify on a release build on a mid-range device.
- **Modern Swift (6.2+)**:
  - Progressive disclosure defaults: `struct`/`enum` before `class` (use `~Copyable` for unique ownership, CoW for large value storage), `let` before `var`, concrete types / `some P` before `any P`.
  - Errors: `throw` (rich enum cases) for recoverable errors, `precondition`/`fatalError` for programmer mistakes, `guard` for early exit.
  - Concurrency: Enable **Approachable Concurrency** (`NonisolatedNonsendingByDefault`) and `@MainActor` default isolation for app targets (`nonisolated` for library APIs). Stay single-threaded on `@MainActor` -> `async`/`await` for I/O -> `@concurrent` only after profiling shows a hang -> `actor` only when needed. Prefer structured concurrency (`async let`, `withTaskGroup`) over `Task.detached`, avoid sharing mutable state across domains, and re-check actor state after every `await`.
