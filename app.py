"""Black Hole Simulator.

Simulates how a non-spinning (Schwarzschild) black hole bends light.
  2D tab: traces light rays past the hole (RK4) and checks the theory.
  3D tab: ray-marches a picture of the hole with an accretion disk.
Units: distances are in Schwarzschild radii (r_s = 1) and light speed c = 1.
"""
import time
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Black Hole Simulator", page_icon="🕳️", layout="wide")

# =====================================================================
# 2D light-ray tracer (RK4)
# =====================================================================
def trace(b_values, x_start=-40.0, dt=0.05, max_steps=6000, bound=45.0):
    """Trace light rays moving in +x at heights b (units of r_s).
    Black hole at the origin, r_s = 1, c = 1. Integrated with RK4."""
    n = len(b_values)
    pos = np.column_stack([np.full(n, x_start), b_values]).astype(float)
    d = np.tile([1.0, 0.0], (n, 1))          # every ray starts heading right
    alive = np.ones(n, bool)
    captured = np.zeros(n, bool)
    trails = [[p.copy()] for p in pos]

    def bend(p, v):
        # Gravity's pull on a ray: strong up close (1/r^4) and bigger for
        # rays with more sideways motion (h = angular momentum).
        to = -p
        r = np.linalg.norm(to, axis=1)
        h = to[:, 0] * v[:, 1] - to[:, 1] * v[:, 0]
        return to * (1.5 * h * h / r**5)[:, None]

    for _ in range(max_steps):
        if not alive.any():
            break
        idx = np.where(alive)[0]
        p, v = pos[idx], d[idx]
        # RK4: sample the slope four times per step and blend them
        k1p, k1d = v, bend(p, v)
        k2p, k2d = v + k1d * dt / 2, bend(p + k1p * dt / 2, v + k1d * dt / 2)
        k3p, k3d = v + k2d * dt / 2, bend(p + k2p * dt / 2, v + k2d * dt / 2)
        k4p, k4d = v + k3d * dt, bend(p + k3p * dt, v + k3d * dt)
        p = p + (k1p + 2 * k2p + 2 * k3p + k4p) * dt / 6
        v = v + (k1d + 2 * k2d + 2 * k3d + k4d) * dt / 6
        v /= np.linalg.norm(v, axis=1)[:, None]   # light always moves at speed 1
        pos[idx], d[idx] = p, v

        r = np.linalg.norm(p, axis=1)
        fell = r < 1.0                            # inside r_s: captured
        out = (np.abs(p[:, 0]) > bound) | (np.abs(p[:, 1]) > bound)
        captured[idx[fell]] = True
        alive[idx[fell | out]] = False
        for i in idx:
            trails[i].append(pos[i].copy())
    return [np.array(t) for t in trails], captured


@st.cache_data(show_spinner=False)
def run(n_rays, spread, dt):
    b = np.linspace(-spread, spread, n_rays)
    trails, captured = trace(b, dt=dt)
    return b, trails, captured


# =====================================================================
# 3D ray-marched renderer (NumPy, CPU)
# =====================================================================
def _hash(x, y):
    # cheap pseudo-random number in [0, 1) for each (x, y) grid point
    return np.modf(np.sin(x * 127.1 + y * 311.7) * 43758.5453)[0] % 1.0


def _vnoise(x, y):
    # smooth "value noise": blends random grid values, used for disk texture
    xi, yi = np.floor(x), np.floor(y)
    xf, yf = x - xi, y - yi
    xf = xf * xf * (3 - 2 * xf)
    yf = yf * yf * (3 - 2 * yf)
    a, b = _hash(xi, yi), _hash(xi + 1, yi)
    c, d = _hash(xi, yi + 1), _hash(xi + 1, yi + 1)
    return a + (b - a) * xf + (c - a) * yf + (a - b - c + d) * xf * yf


def _stars(d):
    # starfield: turn each ray direction into sky coordinates and
    # place a few random bright dots at two different sizes
    theta = np.arccos(np.clip(d[:, 1], -1, 1))
    phi = np.arctan2(d[:, 2], d[:, 0])
    out = np.zeros(len(d))
    for scale, thresh in ((140.0, 0.985), (260.0, 0.99)):
        u, v = phi * scale, theta * scale
        iu, iv = np.floor(u), np.floor(v)
        hsh = _hash(iu, iv)
        fu, fv = u - iu - 0.5, v - iv - 0.5
        star = (hsh > thresh) & (fu * fu + fv * fv < 0.08)
        out += star * (0.5 + 1.5 * _hash(iu + 3, iv + 7))
    return out


def render(w=320, h=180, cam_dist=22.0, yaw=0.6, pitch=0.12,
           disk_in=2.6, disk_out=9.0, steps=260, spin=0.0):
    """Ray-march a Schwarzschild black hole (r_s = 1) with a thin accretion disk."""
    # camera sits on a sphere around the hole and looks at the centre
    cam = np.array([cam_dist * np.cos(pitch) * np.cos(yaw),
                    cam_dist * np.sin(pitch),
                    cam_dist * np.cos(pitch) * np.sin(yaw)])
    fwd = -cam / np.linalg.norm(cam)
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    # one ray per pixel: build a direction for every pixel of the image
    xs = (np.arange(w) - 0.5 * w + 0.5) / h
    ys = (np.arange(h)[::-1] - 0.5 * h + 0.5) / h
    uu, vv = np.meshgrid(xs, ys)
    dirs = fwd + 1.3 * (uu.reshape(-1, 1) * right + vv.reshape(-1, 1) * up)
    vel = dirs / np.linalg.norm(dirs, axis=1)[:, None]
    n = len(vel)
    pos = np.tile(cam, (n, 1))
    h2 = np.sum(np.cross(pos, vel) ** 2, axis=1)   # angular momentum squared

    acc = np.zeros((n, 3))                # light collected per pixel
    T = np.ones(n)                        # how see-through the path still is
    active = np.ones(n, bool)
    captured = np.zeros(n, bool)

    red, orange, yellow = np.array([0.55, 0.08, 0.02]), np.array([1.0, 0.45, 0.08]), np.array([1.0, 0.85, 0.5])

    # march every ray forward in small steps (bigger steps far from the hole)
    for _ in range(steps):
        idx = np.where(active)[0]
        if len(idx) == 0:
            break
        p, v = pos[idx], vel[idx]
        r = np.linalg.norm(p, axis=1)
        fell = r < 1.0                                   # fell into the hole
        gone = (r > 80.0) & (np.sum(p * v, axis=1) > 0)  # flying away to space
        captured[idx[fell]] = True
        keep = ~(fell | gone)
        active[idx[~keep]] = False
        idx, p, v, r = idx[keep], p[keep], v[keep], r[keep]
        if len(idx) == 0:
            break

        # bend the ray toward the hole, then move it one step
        dt = np.clip(0.03 * r, 0.01, 1.5)[:, None]
        a = -1.5 * h2[idx][:, None] * p / (r**5)[:, None]
        v2 = v + a * dt
        v2 /= np.linalg.norm(v2, axis=1)[:, None]
        p2 = p + v2 * dt

        # the disk lies in the plane y = 0; a sign change in y means this
        # step crossed it
        cross = (p[:, 1] * p2[:, 1]) < 0
        if cross.any():
            ci = np.where(cross)[0]
            t = p[ci, 1] / (p[ci, 1] - p2[ci, 1])
            hit = p[ci] + (p2[ci] - p[ci]) * t[:, None]
            rr = np.hypot(hit[:, 0], hit[:, 2])
            ok = (rr > disk_in) & (rr < disk_out)        # inside the ring?
            if ok.any():
                ci, hit, rr, vh = ci[ok], hit[ok], rr[ok], v2[ci[ok]]
                gi = idx[ci]
                phi = np.arctan2(hit[:, 2], hit[:, 0]) + spin * 1.6 / rr**1.5
                nz = 0.4 + 0.6 * _vnoise(rr * 2.5, phi * 3.0 + rr * 0.8) * (0.5 + 0.5 * _vnoise(rr * 6, phi * 7))
                radial = np.clip((rr - disk_in) / 0.5, 0, 1) * np.clip((disk_out - rr) / 2.5, 0, 1)
                temp = (disk_in / rr) ** 0.75            # hotter near the hole
                orb = np.column_stack([-hit[:, 2], np.zeros(len(hit)), hit[:, 0]])
                orb /= np.linalg.norm(orb, axis=1)[:, None]
                vorb = np.sqrt(0.5 / rr) * 0.9           # orbital speed (estimate)
                cosA = np.sum(orb * -vh, axis=1)
                gam = 1 / np.sqrt(1 - vorb**2)
                # Doppler factor: >1 for gas moving toward the camera (brighter)
                D = 1 / (gam * (1 - vorb * cosA))
                # gravitational redshift: light climbing out of the well dims
                grav = np.sqrt(np.maximum(1 - 1 / rr, 0.02))
                shift = D * grav
                tt = np.clip(temp * shift, 0, 1)[:, None]
                c1 = red + (orange - red) * np.clip(tt / 0.5, 0, 1)
                col = c1 + (yellow - c1) * np.clip((tt - 0.5) / 0.5, 0, 1)
                I = nz * radial * shift**3 * (1.2 + 2.5 * temp)
                alpha = np.clip(radial * (0.5 + 0.5 * nz), 0, 0.95)
                acc[gi] += (T[gi] * I * alpha * 0.9)[:, None] * col
                T[gi] *= 1 - alpha
                active[gi[T[gi] < 0.02]] = False

        pos[idx], vel[idx] = p2, v2

    # escaped rays show the stars; captured rays stay black
    sky = np.where(~captured, T, 0.0) * _stars(vel / np.linalg.norm(vel, axis=1)[:, None])
    img = acc + sky[:, None]
    img = img / (1 + img)                    # tone-map very bright values
    img = np.clip(img, 0, 1) ** (1 / 2.2)    # gamma so it looks natural
    return (img.reshape(h, w, 3) * 255).astype(np.uint8)


@st.cache_data(show_spinner=False)
def render_cached(w, h, dist, yaw, pitch, d_in, d_out, spin):
    return render(w, h, dist, yaw, pitch, d_in, d_out, 260, spin)


# =====================================================================
# Page
# =====================================================================
st.title("Black Hole Simulator")
st.caption("Schwarzschild black hole: gravitational lensing, accretion disk and Doppler beaming, computed in Python.")

tab3d, tab2d = st.tabs(["3D render", "2D ray lensing"])

# ---------------------------- 3D tab ---------------------------------
with tab3d:
    left, right = st.columns([1, 3])
    with left:
        with st.form("render_form"):      # form: sliders apply only on Render
            st.subheader("Camera")
            yaw_deg = st.slider("Orbit angle", 0, 360, 34)
            pitch_deg = st.slider("Camera height angle", -60, 80, 7)
            dist = st.slider("Distance (r_s)", 8.0, 40.0, 22.0, step=1.0)
            st.subheader("Accretion disk")
            d_in = st.slider("Inner edge (r_s)", 2.0, 4.0, 2.6, step=0.1)
            d_out = st.slider("Outer edge (r_s)", 5.0, 14.0, 9.0, step=0.5)
            spin_deg = st.slider("Disk rotation phase", 0, 360, 0)
            st.subheader("Quality")
            res = st.selectbox("Resolution", ["Fast 240x135", "Normal 320x180", "High 480x270"], index=1)
            st.form_submit_button("Render")

    w, h = {"Fast": (240, 135), "Normal": (320, 180), "High": (480, 270)}[res.split()[0]]
    with right:
        t0 = time.time()
        with st.spinner("Tracing light rays..."):
            img = render_cached(w, h, dist, np.radians(yaw_deg), np.radians(pitch_deg),
                                d_in, d_out, np.radians(spin_deg))
        st.image(img, width='stretch', caption=f"{w}x{h}, rendered in {time.time() - t0:.1f} s (cached renders are instant)")
        st.caption(
            "The bright left side of the disk is Doppler beaming: matter moving toward you looks brighter. "
            "The ring above and below the hole is the far side of the disk, bent over the top and under the "
            "bottom by the hole's gravity."
        )

# ---------------------------- 2D tab ---------------------------------
with tab2d:
    c1, c2 = st.columns([1, 3])
    with c1:
        mass = st.select_slider(
            "Mass (solar masses)",
            options=[10, 1e3, 1e5, 1e6, 4.0e6, 1e8, 6.5e9],
            value=4.0e6,
            format_func=lambda m: f"{m:,.0f}",
        )
        st.caption("4,000,000 is about Sagittarius A*. 6.5 billion is about M87*.")
        n_rays = st.slider("Number of rays", 11, 121, 61, step=2)
        spread = st.slider("Ray spread (in r_s)", 3.0, 15.0, 8.0, step=0.5)
        dt = st.select_slider("Step size (smaller = more accurate)", [0.2, 0.1, 0.05, 0.025], value=0.05)
        show_ring = st.checkbox("Show photon sphere (1.5 r_s)", True)
        show_isco = st.checkbox("Show innermost stable orbit (3 r_s)", False)

    SOLAR_RS_KM = 2.9532                    # r_s of the Sun, in km
    rs_km = SOLAR_RS_KM * mass
    b_crit = 3 * np.sqrt(3) / 2             # theory: rays closer than this fall in

    b, trails, captured = run(n_rays, spread, dt)
    sim_lo = np.abs(b)[captured].max() if captured.any() else 0.0
    sim_hi = np.abs(b)[~captured].min() if (~captured).any() else float("inf")

    with c2:
        fig, ax = plt.subplots(figsize=(9, 6))
        fig.patch.set_facecolor("#14141f")
        ax.set_facecolor("#14141f")
        for t, cap in zip(trails, captured):
            ax.plot(t[:, 0], t[:, 1], color="#ff5a36" if cap else "#ffe97a", lw=0.9, alpha=0.9)
        ax.add_patch(plt.Circle((0, 0), 1.0, color="black", zorder=5))
        if show_ring:
            ax.add_patch(plt.Circle((0, 0), 1.5, fill=False, ls="--", color="#8a8aa8", zorder=6))
        if show_isco:
            ax.add_patch(plt.Circle((0, 0), 3.0, fill=False, ls=":", color="#6a8aa8", zorder=6))
        ax.set_xlim(-20, 20)
        ax.set_ylim(-15, 15)
        ax.set_aspect("equal")
        ax.set_xlabel("distance (r_s)", color="white")
        ax.set_ylabel("distance (r_s)", color="white")
        ax.tick_params(colors="white")
        for s in ax.spines.values():
            s.set_color("#444")
        st.pyplot(fig)
        plt.close(fig)                      # free memory on every rerun

    m1, m2, m3 = st.columns(3)
    m1.metric("Schwarzschild radius", f"{rs_km:,.1f} km" if rs_km < 1e6 else f"{rs_km:,.3e} km")
    m2.metric("Photon sphere", f"{1.5 * rs_km:,.3g} km")
    m3.metric("Critical impact parameter", f"{b_crit * rs_km:,.3g} km")
    st.write(
        f"**Check against theory:** theory says {b_crit:.3f} r_s. "
        f"The simulation puts it between {sim_lo:.2f} and {sim_hi:.2f} r_s "
        f"({int(captured.sum())} of {len(captured)} rays captured)."
    )

with st.expander("How it works"):
    st.markdown(
        """
- **Schwarzschild radius:** `r_s = 2GM/c²`. Inside it nothing escapes.
- **Bending:** each step turns a ray toward the hole by `1.5 · r_s · h² / r⁵`, where `h` is the ray's
  angular momentum (constant along the path).
- **2D tab:** rays integrated with fourth-order Runge-Kutta (RK4).
- **3D tab:** one ray per pixel is marched through curved space. Where it crosses the disk plane it picks up
  color from a temperature gradient, Doppler beaming and gravitational redshift. Rays that escape show a starfield.
- **Critical impact parameter:** light passing closer than `3√3/2 · r_s ≈ 2.6 r_s` is captured.
- **Simplifications:** non-spinning hole only; the disk is a thin, artistically shaded ring, not full
  radiation physics; the orbital speed behind the Doppler effect is an estimate with a fudge factor.
        """
    )
