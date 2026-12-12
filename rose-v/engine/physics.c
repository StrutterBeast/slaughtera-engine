/* Position-based dynamics: particles, spheres, links, box, spatial hash. */
#include <math.h>
#include <stdlib.h>

typedef struct { float x, y, z; } v3;

static int cell(float v, float size) { return (int)floorf(v / size); }
static unsigned hash(int x, int y, int z) {
    return (unsigned)x * 73856093u ^ (unsigned)y * 19349663u ^ (unsigned)z * 83492791u;
}

/* Move two points so their distance approaches `target`. */
static void separate(v3 *a, v3 *b, float wa, float wb, float target, float k, int only_push) {
    float dx = b->x - a->x, dy = b->y - a->y, dz = b->z - a->z;
    float d = sqrtf(dx*dx + dy*dy + dz*dz);
    if (wa + wb <= 0 || d < 1e-7f || (only_push && d >= target)) return;
    float s = k * (d - target) / (d * (wa + wb));
    a->x += dx*s*wa; a->y += dy*s*wa; a->z += dz*s*wa;
    b->x -= dx*s*wb; b->y -= dy*s*wb; b->z -= dz*s*wb;
}

int step(int n, v3 *p, v3 *q, const float *w, const float *r,
         int nlinks, const int *link, const float *rest, const float *stiff,
         int nobs, const float *obs, int nfields, const float *field,
         const float *gravity, const float *wind, float drag,
         float half, float bounce, float friction, float dt, int iterations) {
    float maxr = 1e-3f;
    for (int i = 0; i < n; i++) if (r[i] > maxr) maxr = r[i];
    float size = 2 * maxr;
    unsigned buckets = 16;
    while (buckets < 2u * (unsigned)n) buckets *= 2;
    int *head = malloc(buckets * sizeof *head), *next = malloc(n * sizeof *next);
    int (*at)[3] = malloc(n * sizeof *at);
    if (!head || !next || !at) { free(head); free(next); free(at); return 1; }

    /* 1. integrate (Verlet: velocity is p - q) */
    for (int i = 0; i < n; i++) {
        if (w[i] <= 0) { q[i] = p[i]; continue; }
        v3 v = { p[i].x - q[i].x, p[i].y - q[i].y, p[i].z - q[i].z };
        v3 a = { gravity[0], gravity[1], gravity[2] };
        a.x += drag * (wind[0] - v.x/dt); a.y += drag * (wind[1] - v.y/dt); a.z += drag * (wind[2] - v.z/dt);
        for (int f = 0; f < nfields; f++) {      /* x, y, z, strength */
            const float *s = field + 4*f;
            float dx = s[0]-p[i].x, dy = s[1]-p[i].y, dz = s[2]-p[i].z;
            float d2 = dx*dx + dy*dy + dz*dz + 0.25f, k = s[3] / (d2 * sqrtf(d2));
            a.x += dx*k; a.y += dy*k; a.z += dz*k;
        }
        q[i] = p[i];
        p[i].x += v.x + a.x*dt*dt; p[i].y += v.y + a.y*dt*dt; p[i].z += v.z + a.z*dt*dt;
    }

    for (int it = 0; it < iterations; it++) {
        /* 2. links (cloth, rope, soft structures) */
        for (int l = 0; l < nlinks; l++) {
            int i = link[2*l], j = link[2*l+1];
            separate(&p[i], &p[j], w[i], w[j], rest[l], stiff[l], 0);
        }
        /* 3. particle-particle collisions */
        for (unsigned b = 0; b < buckets; b++) head[b] = -1;
        for (int i = 0; i < n; i++) {
            at[i][0] = cell(p[i].x, size); at[i][1] = cell(p[i].y, size); at[i][2] = cell(p[i].z, size);
            unsigned b = hash(at[i][0], at[i][1], at[i][2]) & (buckets - 1);
            next[i] = head[b]; head[b] = i;
        }
        for (int i = 0; i < n; i++)
            for (int c = 0; c < 27; c++) {
                int x = at[i][0] + c%3 - 1, y = at[i][1] + c/3%3 - 1, z = at[i][2] + c/9 - 1;
                for (int j = head[hash(x, y, z) & (buckets - 1)]; j >= 0; j = next[j])
                    if (j > i && at[j][0] == x && at[j][1] == y && at[j][2] == z)
                        separate(&p[i], &p[j], w[i], w[j], r[i] + r[j], 1.0f, 1);
            }
        /* 4. static sphere obstacles (x, y, z, radius) */
        for (int i = 0; i < n; i++)
            for (int o = 0; o < nobs; o++) {
                v3 c = { obs[4*o], obs[4*o+1], obs[4*o+2] };
                separate(&p[i], &c, w[i], 0, r[i] + obs[4*o+3], 1.0f, 1);
            }
    }

    /* 5. floor and walls */
    for (int i = 0; i < n; i++) {
        if (w[i] <= 0) continue;
        if (p[i].y < r[i]) {
            float vy = p[i].y - q[i].y;
            p[i].y = r[i];
            q[i].y = r[i] + (vy < 0 ? vy * bounce : 0);
            q[i].x += (p[i].x - q[i].x) * friction;
            q[i].z += (p[i].z - q[i].z) * friction;
        }
        float lim = half - r[i];
        if (p[i].x >  lim) p[i].x =  lim;
        if (p[i].x < -lim) p[i].x = -lim;
        if (p[i].z >  lim) p[i].z =  lim;
        if (p[i].z < -lim) p[i].z = -lim;
    }
    free(head); free(next); free(at);
    return 0;
}
