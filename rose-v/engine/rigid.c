/* Rigid bodies: spheres and oriented boxes, sequential impulses with friction. */
#include <math.h>
#include <stdlib.h>

typedef struct { double x, y, z; } V;
typedef struct { V p; double q[4]; V v, w, h; double im; V ii; double e, mu, shape; } Body;
typedef struct { int a, b; V n, ra, rb; double depth, bounce, jn, jt1, jt2; } Contact;
typedef struct { Contact *c; int n, cap; } List;

static V add(V a, V b) { return (V){a.x+b.x, a.y+b.y, a.z+b.z}; }
static V sub(V a, V b) { return (V){a.x-b.x, a.y-b.y, a.z-b.z}; }
static V mul(V a, double s) { return (V){a.x*s, a.y*s, a.z*s}; }
static double dot(V a, V b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static V cross(V a, V b) { return (V){a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
static double at(V a, int i) { return i == 0 ? a.x : i == 1 ? a.y : a.z; }

static void axes(const Body *b, V r[3]) {
    double w = b->q[0], x = b->q[1], y = b->q[2], z = b->q[3];
    r[0] = (V){1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)};
    r[1] = (V){2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)};
    r[2] = (V){2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)};
}

static void contact(List *l, const Body *bodies, int a, int b, V point, V n, double depth) {
    if (l->n >= l->cap) return;
    l->c[l->n++] = (Contact){a, b, n, sub(point, bodies[a].p), sub(point, bodies[b].p), depth, 0, 0, 0, 0};
}

static void sphere_sphere(List *l, const Body *s, int a, int b) {
    V d = sub(s[b].p, s[a].p);
    double len = sqrt(dot(d, d)), pen = s[a].h.x + s[b].h.x - len;
    if (pen < 0) return;
    V n = len > 1e-9 ? mul(d, 1/len) : (V){0, 1, 0};
    contact(l, s, a, b, add(s[a].p, mul(n, s[a].h.x - pen/2)), n, pen);
}

static void sphere_box(List *l, const Body *s, int a, int b) {
    V r[3], d = sub(s[a].p, s[b].p); axes(&s[b], r);
    double loc[3], cl[3], radius = s[a].h.x, best = 1e30; int inside = 1, face = 0;
    for (int i = 0; i < 3; i++) {
        double h = at(s[b].h, i);
        loc[i] = dot(d, r[i]); cl[i] = fmax(-h, fmin(h, loc[i]));
        if (cl[i] != loc[i]) inside = 0;
        if (h - fabs(loc[i]) < best) { best = h - fabs(loc[i]); face = i; }
    }
    V out, point; double pen;
    if (inside) {
        out = mul(r[face], loc[face] < 0 ? -1 : 1); pen = radius + best; point = s[a].p;
    } else {
        point = add(s[b].p, add(mul(r[0], cl[0]), add(mul(r[1], cl[1]), mul(r[2], cl[2]))));
        V gap = sub(s[a].p, point);
        double len = sqrt(dot(gap, gap));
        if (len > radius || len < 1e-12) return;
        out = mul(gap, 1/len); pen = radius - len;
    }
    contact(l, s, a, b, point, mul(out, -1), pen);
}

/* Keep the part of polygon `in` where dot(p, n) <= limit. */
static int clip(const V *in, int count, V n, double limit, V *out) {
    int m = 0;
    for (int i = 0; i < count; i++) {
        V p = in[i], q = in[(i+1) % count];
        double dp = dot(p, n) - limit, dq = dot(q, n) - limit;
        if (dp <= 0) out[m++] = p;
        if (dp * dq < 0) out[m++] = add(p, mul(sub(q, p), dp / (dp - dq)));
    }
    return m;
}

static double reach(const V r[3], V h, V n) {
    return fabs(dot(r[0], n))*h.x + fabs(dot(r[1], n))*h.y + fabs(dot(r[2], n))*h.z;
}

static void box_box(List *l, const Body *s, int a, int b) {
    V ra[3], rb[3], d = sub(s[b].p, s[a].p), normal = {0, 1, 0};
    axes(&s[a], ra); axes(&s[b], rb);
    double best = 1e30; int kind = 0;
    for (int k = 0; k < 15; k++) {                      /* separating axis test */
        V n = k < 3 ? ra[k] : k < 6 ? rb[k-3] : cross(ra[(k-6)/3], rb[(k-6)%3]);
        double len = sqrt(dot(n, n));
        if (len < 1e-6) continue;
        n = mul(n, 1/len);
        if (dot(n, d) < 0) n = mul(n, -1);
        double o = reach(ra, s[a].h, n) + reach(rb, s[b].h, n) - dot(n, d);
        if (o < 0) return;
        if (k < 6 ? o < best - 1e-6 : o < best*0.95 - 1e-3) { best = o; kind = k; normal = n; }
    }
    if (kind >= 6) {                                    /* edge against edge */
        int i = (kind-6)/3, j = (kind-6)%3;
        V p = s[a].p, q = s[b].p, u = ra[i], v = rb[j];
        for (int k = 0; k < 3; k++) {
            if (k != i) p = add(p, mul(ra[k], (dot(ra[k], normal) > 0 ? 1 : -1) * at(s[a].h, k)));
            if (k != j) q = add(q, mul(rb[k], (dot(rb[k], normal) < 0 ? 1 : -1) * at(s[b].h, k)));
        }
        V w = sub(p, q);
        double uv = dot(u, v), den = 1 - uv*uv;
        double t = (uv*dot(v, w) - dot(u, w)) / den, k2 = (dot(v, w) - uv*dot(u, w)) / den;
        contact(l, s, a, b, mul(add(add(p, mul(u, t)), add(q, mul(v, k2))), 0.5), normal, best);
        return;
    }
    /* face contact: clip the incident face against the reference face */
    int ref = kind < 3 ? a : b, inc = kind < 3 ? b : a, ri = kind % 3, face = 0;
    V *R = kind < 3 ? ra : rb, *I = kind < 3 ? rb : ra;
    V n = kind < 3 ? normal : mul(normal, -1);
    for (int i = 1; i < 3; i++) if (fabs(dot(I[i], n)) > fabs(dot(I[face], n))) face = i;
    int u = (face+1) % 3, v = (face+2) % 3;
    V c = add(s[inc].p, mul(I[face], (dot(I[face], n) > 0 ? -1 : 1) * at(s[inc].h, face)));
    V du = mul(I[u], at(s[inc].h, u)), dv = mul(I[v], at(s[inc].h, v));
    V poly[16] = {add(c, add(du, dv)), add(c, sub(dv, du)), sub(c, add(du, dv)), add(c, sub(du, dv))}, tmp[16];
    int count = 4;
    for (int side = 0; side < 4; side++) {
        int ax = (ri + 1 + side/2) % 3;
        V m = mul(R[ax], side % 2 ? -1 : 1);
        count = clip(poly, count, m, dot(s[ref].p, m) + at(s[ref].h, ax), tmp);
        for (int i = 0; i < count; i++) poly[i] = tmp[i];
    }
    for (int i = 0; i < count; i++) {
        double depth = at(s[ref].h, ri) - dot(sub(poly[i], s[ref].p), n);
        if (depth >= 0) contact(l, s, a, b, poly[i], normal, depth);
    }
}

/* world-space inverse inertia applied to t */
static V spin(const Body *b, V t) {
    V r[3], o = {0, 0, 0}; axes(b, r);
    for (int i = 0; i < 3; i++) o = add(o, mul(r[i], dot(r[i], t) * at(b->ii, i)));
    return o;
}
static V relative(const Body *s, const Contact *c) {
    return sub(add(s[c->b].v, cross(s[c->b].w, c->rb)), add(s[c->a].v, cross(s[c->a].w, c->ra)));
}
static double mass_along(const Body *s, const Contact *c, V d) {
    double k = s[c->a].im + s[c->b].im
             + dot(d, cross(spin(&s[c->a], cross(c->ra, d)), c->ra))
             + dot(d, cross(spin(&s[c->b], cross(c->rb, d)), c->rb));
    return k > 0 ? 1/k : 0;
}
static void impulse(Body *s, const Contact *c, V j) {
    Body *a = &s[c->a], *b = &s[c->b];
    a->v = sub(a->v, mul(j, a->im)); a->w = sub(a->w, spin(a, cross(c->ra, j)));
    b->v = add(b->v, mul(j, b->im)); b->w = add(b->w, spin(b, cross(c->rb, j)));
}

int rigid_step(int count, Body *s, const V *gravity, double dt, int iterations) {
    List l = { malloc((16*count + 64) * sizeof(Contact)), 0, 16*count + 64 };
    if (!l.c) return 1;
    for (int i = 0; i < count; i++) if (s[i].im > 0) s[i].v = add(s[i].v, mul(*gravity, dt));
    for (int i = 0; i < count; i++)
        for (int j = i+1; j < count; j++) {
            if (s[i].im == 0 && s[j].im == 0) continue;
            V d = sub(s[j].p, s[i].p);
            double r = (s[i].shape ? sqrt(dot(s[i].h, s[i].h)) : s[i].h.x)
                     + (s[j].shape ? sqrt(dot(s[j].h, s[j].h)) : s[j].h.x);
            if (dot(d, d) > r*r) continue;
            if (s[i].shape && s[j].shape) box_box(&l, s, i, j);
            else if (s[i].shape) sphere_box(&l, s, j, i);
            else if (s[j].shape) sphere_box(&l, s, i, j);
            else sphere_sphere(&l, s, i, j);
        }
    for (int i = 0; i < l.n; i++) {
        Contact *c = &l.c[i];
        double vn = dot(relative(s, c), c->n);
        double e = fmax(s[c->a].e, s[c->b].e);
        c->bounce = fmax(vn < -1 ? -e*vn : 0, 0.2/dt * fmax(c->depth - 0.005, 0));
    }
    for (int it = 0; it < iterations; it++)
        for (int i = 0; i < l.n; i++) {
            Contact *c = &l.c[i];
            double old = c->jn;
            c->jn = fmax(0, old + (c->bounce - dot(relative(s, c), c->n)) * mass_along(s, c, c->n));
            impulse(s, c, mul(c->n, c->jn - old));
            V t1 = fabs(c->n.x) < 0.7 ? cross(c->n, (V){1,0,0}) : cross(c->n, (V){0,1,0});
            t1 = mul(t1, 1/sqrt(dot(t1, t1)));
            V t2 = cross(c->n, t1);
            double o1 = c->jt1, o2 = c->jt2, limit = sqrt(s[c->a].mu * s[c->b].mu) * c->jn;
            double x = o1 - dot(relative(s, c), t1) * mass_along(s, c, t1);
            double y = o2 - dot(relative(s, c), t2) * mass_along(s, c, t2);
            double len = sqrt(x*x + y*y), k = len > limit ? limit/len : 1;   /* friction cone */
            c->jt1 = x*k; c->jt2 = y*k;
            impulse(s, c, add(mul(t1, c->jt1 - o1), mul(t2, c->jt2 - o2)));
        }
    for (int i = 0; i < count; i++) {
        Body *b = &s[i];
        if (b->im == 0) continue;
        b->p = add(b->p, mul(b->v, dt));
        double w = b->q[0], x = b->q[1], y = b->q[2], z = b->q[3], h = dt/2, n = 0;
        V o = b->w;
        b->q[0] += h*(-o.x*x - o.y*y - o.z*z); b->q[1] += h*(o.x*w + o.y*z - o.z*y);
        b->q[2] += h*(o.y*w + o.z*x - o.x*z);  b->q[3] += h*(o.z*w + o.x*y - o.y*x);
        for (int k = 0; k < 4; k++) n += b->q[k]*b->q[k];
        for (int k = 0; k < 4; k++) b->q[k] /= sqrt(n);
    }
    free(l.c);
    return 0;
}
