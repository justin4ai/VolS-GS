import math
import os
from collections import namedtuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.cuda_graph import GraphedFunction

Geometry = namedtuple("Geometry", "occ mask faces area dx idx")
Level = namedtuple("Level", "mask kf fd dg idx")

_AXES = [(tuple(slice(1, None) if k == ax else slice(None) for k in range(3)),
          tuple(slice(None, -1) if k == ax else slice(None) for k in range(3)))
         for ax in range(3)]

_KERNELS = None


def _kernels():
    global _KERNELS
    if _KERNELS is None:
        from torch.utils.cpp_extension import load
        _KERNELS = load(name="transport",
                        sources=[os.path.join(os.path.dirname(__file__), "cuda", "transport.cu")],
                        extra_cuda_cflags=["-O3", "-fmad=false"])
    return _KERNELS


def _pool(x):
    return F.avg_pool3d(x.permute(3, 0, 1, 2)[None], 2)[0].permute(1, 2, 3, 0)


def _faces(occ):
    faces = [torch.minimum(occ[a], occ[b])[..., None] for a, b in _AXES]
    grad2 = 0.0
    for a, b in _AXES:
        d = torch.zeros_like(occ)
        d[a] += occ[a] - occ[b]
        d[b] += occ[a] - occ[b]
        grad2 = grad2 + (0.5 * d) ** 2
    return faces, grad2.sqrt()


def _surface_area(grad, occ):
    mask = (occ > 0.0).float()
    area = F.avg_pool3d(grad[None, None], 3, 1, 1)[0, 0]
    return area * ((grad * mask).sum() / (area * mask).sum().clamp_min(1e-20))


def _build_geometry(occ, dx, num_levels=3):
    levels = []
    for i in range(num_levels):
        if i > 0:
            occ = F.avg_pool3d(occ[None, None], 2)[0, 0].contiguous()
            dx = dx * 2.0
        faces, grad = _faces(occ)
        mask = (occ > 0.0).float()
        idx = mask.reshape(-1).nonzero().squeeze(1).int()
        levels.append(Geometry(occ, mask, faces, _surface_area(grad, occ), dx, idx))
    return levels


def _build_levels(geometry, kappa, sigma_a, A, fused):
    levels = []
    for i, g in enumerate(geometry):
        if i > 0:
            kappa, sigma_a = _pool(kappa), _pool(sigma_a)
        if fused:
            kf0, kf1, kf2, fd, dg = _kernels().assemble(
                kappa.contiguous(), sigma_a.contiguous(), g.occ, *(f.contiguous() for f in g.faces),
                g.area.contiguous(), float(np.float32(1.0) / np.float32(g.dx ** 2)),
                float(np.float32(1.0) / np.float32(2.0 * A * g.dx)), g.idx)
            levels.append(Level(g.mask, (kf0, kf1, kf2), fd, dg, g.idx))
            continue
        k = kappa / g.dx ** 2
        kf = [2.0 * k[a] * k[b] / (k[a] + k[b]).clamp_min(1e-30) * f for (a, b), f in zip(_AXES, g.faces)]
        fd = torch.zeros_like(kappa)
        for (a, b), w in zip(_AXES, kf):
            fd[a] += w
            fd[b] += w
        levels.append(Level(g.mask, kf, fd, _diagonal(g, sigma_a, A), None))
    return levels


def _diagonal(g, sigma_a, A):
    return (sigma_a * g.occ[..., None] + g.area[..., None] / (2.0 * A * g.dx)).clamp_min(1e-20)


def _apply(x, lv):
    if lv.idx is not None:
        return _kernels().apply(x.contiguous(), *lv.kf, lv.dg, lv.mask, lv.idx)
    mask = lv.mask[..., None]
    p = x * mask
    out = torch.zeros_like(x)
    for (a, b), w in zip(_AXES, lv.kf):
        flux = (p[a] - p[b]) * w
        out[a] += flux
        out[b] -= flux
    return (out + lv.dg * x) * mask


def _residual(x, b, lv):
    if lv.idx is not None:
        return _kernels().residual(x.contiguous(), b.contiguous(), *lv.kf, lv.dg, lv.mask, lv.idx)
    return b * lv.mask[..., None] - _apply(x, lv)


def _smooth(x, b, lv, steps=2, omega=0.8):
    if lv.idx is not None:
        for _ in range(steps):
            x = _kernels().jacobi(x.contiguous(), b.contiguous(), *lv.kf, lv.dg, lv.fd, lv.mask, omega, lv.idx)
        return x
    diag = (lv.fd + lv.dg).clamp_min(1e-30)
    for _ in range(steps):
        x = x + omega * _residual(x, b, lv) / diag
    return x


def _vcycle(b, levels, i=0):
    lv = levels[i]
    x = _smooth(torch.zeros_like(b), b, lv)
    if i + 1 < len(levels):
        r = _pool(_residual(x, b, lv)) * levels[i + 1].mask[..., None]
        e = _vcycle(r, levels, i + 1)
        e = F.interpolate(e.permute(3, 0, 1, 2)[None], scale_factor=2,
                          mode="trilinear", align_corners=False)[0].permute(1, 2, 3, 0)
        x = x + e * lv.mask[..., None]
    return _smooth(x, b, lv)


def _dot(x, y):
    return (x * y).sum((0, 1, 2))


def _cg(b, levels, iters, tol=None):
    lv = levels[0]
    mask = lv.mask[..., None]
    x = torch.zeros_like(b)
    r = b * mask
    z = _vcycle(r, levels) * mask
    p = z
    rz = _dot(r, z)
    b_norm = _dot(b, b).sqrt().clamp_min(1e-20)
    for i in range(iters):
        Ap = _apply(p, lv)
        alpha = rz / _dot(p, Ap).clamp_min(1e-30)
        x = x + alpha * p
        r = r - alpha * Ap
        if tol is not None and i % 3 == 2 and float((_dot(r, r).sqrt() / b_norm).max()) < tol:
            break
        z = _vcycle(r, levels) * mask
        rz_new = _dot(r, z)
        p = z + (rz_new / rz.clamp_min(1e-30)) * p
        rz = rz_new
    return x


class _DiffusionSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dg, b, levels, iters, tol):
        phi = _cg(b, levels, iters, tol)
        ctx.save_for_backward(phi)
        ctx.args = (levels, iters, tol)
        return phi

    @staticmethod
    def backward(ctx, grad):
        phi, = ctx.saved_tensors
        adjoint = _cg(grad.contiguous(), *ctx.args)
        return -(adjoint * phi), adjoint, None, None, None


class VolumetricSSS(nn.Module):
    GRID = 64
    SIGMA_MIN = 1e-3
    MAX_WINDING_SAMPLES = 8192
    MARCH_STEPS = 32
    CG_ITERS, CG_TOL = 20, 1e-3
    SHELL_OCC = 0.6
    OCC_MIN = 0.25
    FILL_COARSEN, FILL_ITERS = 4, 12
    SCALE_CELLS = 6.0
    BASIS_LIGHTS, BASIS_SIZE = 128, 64
    RENDER_CG_ITERS = 8

    def __init__(self, neural_material_size, sigma_max=25.0, eta=1.0, scatter_steps=32, rebuild_interval=300):
        super().__init__()
        self.sigma_max = sigma_max
        self.eta = eta
        self.scatter_steps = scatter_steps
        self.rebuild_interval = rebuild_interval

        fdr = -1.440 / eta ** 2 + 0.710 / eta + 0.668 + 0.0636 * eta
        self.A = (1.0 + fdr) / (1.0 - fdr)

        self.material = nn.Sequential(
            nn.Linear(3 * 27 + 3 + neural_material_size, 128), nn.ReLU(True),
            nn.Linear(128, 128), nn.ReLU(True),
            nn.Linear(128, 6),
        )
        nn.init.zeros_(self.material[-1].weight)
        nn.init.constant_(self.material[-1].bias[:3], math.log(math.expm1(1.5)))
        nn.init.constant_(self.material[-1].bias[3:], math.log(math.expm1(0.15)))
        self.log_gain = nn.Parameter(torch.zeros(1))

        self.skip_solve = False
        self.energy = None
        self._num_points = -1
        self._calls = 0
        self._basis = None
        self._graphed = GraphedFunction(self._transport)

    def medium(self, x):
        out = self.SIGMA_MIN + (self.sigma_max - self.SIGMA_MIN) * torch.sigmoid(self.material(x))
        sigma_s, sigma_a = out[:, 0:3], out[:, 3:6]
        sigma_t = (sigma_s + sigma_a).clamp(self.SIGMA_MIN, self.sigma_max * 2)
        albedo = (sigma_s / sigma_t).clamp(1e-3, 0.999)
        return sigma_t, albedo

    def _winding_occupancy(self, xyz, normal, scales, cells):
        step = max(1, xyz.shape[0] // self.MAX_WINDING_SAMPLES)
        sub = torch.arange(0, xyz.shape[0], step, device=xyz.device)[:self.MAX_WINDING_SAMPLES]
        points = xyz[sub]
        n = F.normalize(normal[sub], dim=-1)
        n = torch.where(((points - xyz.mean(0)) * n).sum(-1, keepdim=True) < 0, -n, n)
        s = torch.sort(scales[sub], dim=-1, descending=True).values
        area = math.pi * s[:, 0] * s[:, 1]
        winding = []
        for chunk in cells.reshape(-1, 3).split(16384):
            d = points[None] - chunk[:, None]
            r3 = d.norm(dim=-1).clamp_min(1e-6).pow(3)
            winding.append((area[None] * (n[None] * d).sum(-1) / r3).sum(-1))
        winding = torch.cat(winding) / (4.0 * math.pi)
        occ = winding / winding.quantile(0.995).clamp_min(1e-8)
        return occ.clamp(0.0, 1.0).reshape(cells.shape[:3])

    def _cell_index(self, xyz):
        G = self.GRID
        i = ((xyz - self._lo) / (self._hi - self._lo) * G).long().clamp(0, G - 1)
        return (i[:, 2] * G + i[:, 1]) * G + i[:, 0]

    @torch.no_grad()
    def _build_domain(self, xyz, normal, scales):
        G = self.GRID
        lo = torch.quantile(xyz, 0.002, dim=0)
        hi = torch.quantile(xyz, 0.998, dim=0)
        pad = 0.05 * (hi - lo).max()
        self._lo, self._hi = lo, hi = lo - pad, hi + pad
        self._dx = float(((hi - lo) / G).mean())

        x, y, z = [lo[i] + (hi[i] - lo[i]) * (torch.arange(G, device=xyz.device) + 0.5) / G for i in range(3)]
        zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
        cells = torch.stack([xx, yy, zz], -1)

        occ = self._winding_occupancy(xyz, normal, scales, cells)
        shell = torch.zeros(G ** 3, device=xyz.device)
        shell[self._cell_index(xyz)] = 1.0
        shell = F.max_pool3d(shell.reshape(1, 1, G, G, G), 3, 1, 1)[0, 0]
        occ = torch.maximum(occ, shell * self.SHELL_OCC)
        occ = torch.where(occ < self.OCC_MIN, torch.zeros_like(occ), occ)

        self._geometry = _build_geometry(occ, self._dx)
        self._occ = occ
        self._mask = self._geometry[0].mask
        self._active = self._geometry[0].idx.long()
        self._cells = cells.reshape(-1, 3)[self._active]
        self._cell_occ = occ.reshape(-1)[self._active][:, None]
        if self.training:
            self._knn = torch.cat([torch.cdist(q, xyz).topk(9, largest=False).indices[:, 1:]
                                   for q in xyz.split(4096)])

    def _update_domain(self, xyz, normal, scales):
        stale = self._num_points != xyz.shape[0]
        if self.training:
            stale = stale or self._calls % self.rebuild_interval == 0
            self._calls += 1
        if stale:
            self._build_domain(xyz.detach(), normal.detach(), scales.detach())
            self._num_points = xyz.shape[0]

    def _splat_to_grid(self, xyz, values):
        G, C = self.GRID, values.shape[-1]
        index = self._cell_index(xyz)
        f = torch.zeros(G ** 3, C, device=xyz.device).index_add(0, index, values)
        w = torch.zeros(G ** 3, 1, device=xyz.device).index_add(0, index, torch.ones_like(values[:, :1]))
        f = f.reshape(G, G, G, C).permute(3, 0, 1, 2)[None]
        w = w.reshape(G, G, G, 1).permute(3, 0, 1, 2)[None]
        f = F.avg_pool3d(F.pad(f, (1,) * 6, mode="replicate"), 3, 1)
        w = F.avg_pool3d(F.pad(w, (1,) * 6, mode="replicate"), 3, 1)

        wc = F.avg_pool3d(w, self.FILL_COARSEN)
        coarse = F.avg_pool3d(f, self.FILL_COARSEN) / wc.clamp_min(1e-12)
        known = (wc > 1e-12).float()
        kernel = torch.ones(1, 1, 3, 3, 3, device=xyz.device)
        for _ in range(self.FILL_ITERS):
            den = F.conv3d(F.pad(known, (1,) * 6), kernel)
            num = F.conv3d(F.pad(coarse * known, (1,) * 6), kernel.expand(C, 1, 3, 3, 3), groups=C)
            fill = ((known < 0.5) & (den > 0.5)).float()
            coarse = coarse * (1 - fill) + num / den.clamp_min(1e-12) * fill
            known = torch.clamp(known + fill, max=1.0)
        coarse = F.interpolate(coarse, size=(G, G, G), mode="trilinear", align_corners=False)
        covered = (w > 1e-12).float()
        f = f / w.clamp_min(1e-12) * covered + coarse * (1 - covered)
        return f[0].permute(1, 2, 3, 0)

    def _to_dense(self, values):
        G = self.GRID
        out = torch.zeros(G ** 3, values.shape[-1], device=values.device)
        return out.index_copy(0, self._active, values).reshape(G, G, G, -1)

    def _from_dense(self, grid):
        return grid.reshape(-1, grid.shape[-1]).index_select(0, self._active)

    def _sample(self, grid, points):
        u = (points - self._lo) / (self._hi - self._lo) * 2.0 - 1.0
        v = F.grid_sample(grid.permute(3, 0, 1, 2)[None], u.reshape(1, 1, 1, -1, 3),
                          mode="bilinear", padding_mode="zeros", align_corners=False)
        return v.reshape(grid.shape[-1], -1).T.reshape(*points.shape[:-1], grid.shape[-1])

    def _clip_ray(self, origin, direction):
        inv = 1.0 / torch.where(direction.abs() < 1e-9, torch.full_like(direction, 1e-9), direction)
        ta, tb = (self._lo - origin) * inv, (self._hi - origin) * inv
        t0 = torch.minimum(ta, tb).max(-1).values.clamp_min(0.0)
        t1 = torch.maximum(ta, tb).min(-1).values
        return t0, t1

    def _march(self, origin, direction, t0, length):
        S = self.MARCH_STEPS
        u = (torch.arange(S, device=origin.device, dtype=origin.dtype) + 0.5) / S
        t = t0[:, None] + u[None, :] * length[:, None]
        points = origin[:, None, :] + direction[:, None, :] * t[..., None]
        return self._sample(self._occ[..., None], points)[..., 0]

    def _light_depth(self, origin, light_pos):
        d = light_pos - origin
        dist = d.norm(dim=-1).clamp_min(1e-6)
        direction = d / dist[:, None]
        t0, t1 = self._clip_ray(origin, direction)
        length = (torch.minimum(t1, dist).clamp_min(0.0) - t0).clamp_min(0.0)
        return self._march(origin, direction, t0, length).mean(1) * length, dist

    def _first_scatter(self, sigma_s, sigma_t, light_pos):
        tau, dist = self._light_depth(self._cells, light_pos)
        return sigma_s * (torch.exp(-sigma_t * tau[:, None]) / (dist * dist)[:, None])

    @torch.no_grad()
    def _build_basis(self, sigma_s, sigma_t, levels, light_pos):
        n = self.BASIS_LIGHTS
        center = 0.5 * (self._lo + self._hi)
        radius = (light_pos[0] - center).norm()
        i = torch.arange(n, device=center.device, dtype=torch.float32) + 0.5
        polar = torch.acos(1.0 - 2.0 * i / n)
        azimuth = math.pi * (1.0 + 5.0 ** 0.5) * i
        shell = torch.stack([torch.sin(polar) * torch.cos(azimuth),
                             torch.sin(polar) * torch.sin(azimuth),
                             torch.cos(polar)], -1)
        lights = center + shell * (radius * (0.8 + 0.5 * i / n))[:, None]

        solutions = []
        for light in lights:
            b = self._to_dense(self._first_scatter(sigma_s, sigma_t, light[None]) * self._cell_occ)
            solutions.append(self._from_dense(_cg(b, levels, self.CG_ITERS, self.CG_TOL)).reshape(-1))
        _, _, Vt = torch.linalg.svd(torch.stack(solutions).double(), full_matrices=False)
        U = Vt[:self.BASIS_SIZE].float().contiguous()
        AU = torch.stack([self._from_dense(_apply(self._to_dense(u.reshape(-1, 3)), levels[0])).reshape(-1)
                          for u in U])
        gram = AU.double() @ AU.double().T
        gram = gram + 1e-10 * torch.eye(len(U), device=gram.device, dtype=gram.dtype) * gram.diagonal().mean()
        return U, AU, torch.linalg.inv(gram).float()

    def _fluence(self, source, sigma_s, sigma_t, sigma_a_grid, levels, light_pos):
        b = self._to_dense(source * self._cell_occ)
        if self.skip_solve:
            return torch.zeros_like(b)
        if self.training:
            dg = _diagonal(self._geometry[0], sigma_a_grid, self.A)
            return _DiffusionSolve.apply(dg, b, levels, self.CG_ITERS, self.CG_TOL)
        if self._basis is None:
            self._basis = self._build_basis(sigma_s, sigma_t, levels, light_pos)
        U, AU, gram_inv = self._basis
        x = ((gram_inv @ (AU @ self._from_dense(b).reshape(-1))) @ U).reshape(-1, 3)
        x = self._to_dense(x)
        return x + _cg(_residual(x, b, levels[0]), levels, self.RENDER_CG_ITERS)

    def _single_scatter(self, xyz, wo, sigma_t, source):
        J = self._to_dense(source)
        M, S = self.scatter_steps, self.MARCH_STEPS
        if not self.training:
            return _kernels().single_scatter(xyz, wo, sigma_t, self._occ, J, self._mask, self._lo, self._hi, S, M)
        t0, t1 = self._clip_ray(xyz, -wo)
        t1 = t1.clamp_min(0.0)
        length = (t1 - t0).clamp_min(1e-8)
        ds = (length / S)[:, None]
        occ = self._march(xyz, -wo, t0, length)
        cum = torch.cumsum(occ * ds, 1)
        depth = cum[:, -1].clamp_min(1e-8)

        u = (torch.arange(M, device=xyz.device, dtype=xyz.dtype) + 0.5) / M
        u = u[None, :] * depth[:, None]
        k = torch.searchsorted(cum, u).clamp_max(S - 1)
        start = torch.gather(cum - occ * ds, 1, k)
        t = t0[:, None] + k.to(u.dtype) * ds + (u - start) / torch.gather(occ, 1, k).clamp_min(1e-4)
        t = torch.minimum(t.clamp_min(0.0), t1[:, None])

        points = xyz[:, None, :] - wo[:, None, :] * t[..., None]
        Jv = self._sample(J, points) / self._sample(self._mask[..., None], points).clamp_min(0.25)
        L = (Jv * torch.exp(-sigma_t[:, None, :] * u[..., None])).sum(1)
        return L * (depth / M)[:, None] / (4 * math.pi), depth

    def _fresnel_transmittance(self, cos_o):
        c = cos_o.abs().clamp(1e-6, 1.0)
        g2 = self.eta ** 2 - 1.0 + c * c
        g = g2.clamp_min(1e-12).sqrt()
        a = (g - c) / (g + c)
        b = ((g + c) * c - 1.0) / ((g - c) * c + 1.0).abs().clamp_min(1e-6)
        reflectance = (0.5 * a * a * (1.0 + b * b)).clamp(0.0, 1.0)
        return 1.0 - torch.where(g2 <= 0, torch.ones_like(reflectance), reflectance)

    def _medium_energy(self, sigma_t, albedo, scales):
        log_sigma = torch.log(sigma_t.mean(-1, keepdim=True).clamp_min(1e-4))
        albedo = albedo.mean(-1, keepdim=True)
        smoothness = ((log_sigma - log_sigma[self._knn].mean(1)) ** 2).mean() \
            + ((albedo - albedo[self._knn].mean(1)) ** 2).mean()
        excess = (scales.max(-1).values - self.SCALE_CELLS * self._dx).clamp_min(0.0)
        return smoothness + excess.pow(2).mean() / max(self._dx ** 2, 1e-12)

    def _transport(self, x, xyz, normal, wo, scales, light_pos):
        xyz, light_pos = xyz.detach(), light_pos.detach()
        normal, wo = F.normalize(normal.detach(), dim=-1), F.normalize(wo.detach(), dim=-1)

        sigma_t, albedo = self.medium(x)
        if self.training:
            self.energy = self._medium_energy(sigma_t, albedo, scales)

        grid = self._splat_to_grid(xyz, torch.cat([1.0 / (3.0 * sigma_t), (1.0 - albedo) * sigma_t,
                                                   albedo * sigma_t], -1))
        kappa, sigma_a, sigma_s = grid[..., 0:3], grid[..., 3:6], grid[..., 6:9]
        with torch.no_grad():
            levels = _build_levels(self._geometry, kappa, sigma_a, self.A, fused=not self.training)
        cell_sigma_s, cell_sigma_t = self._from_dense(sigma_s), self._from_dense(sigma_a + sigma_s)

        source = self._first_scatter(cell_sigma_s, cell_sigma_t, light_pos)
        phi = self._fluence(source, cell_sigma_s, cell_sigma_t, sigma_a, levels, light_pos)
        phi = self._sample(phi, xyz - normal * self._dx).clamp_min(0.0)
        multiple = (1.0 + 1.0 / self.A) / (4 * math.pi) * phi
        single, view_depth = self._single_scatter(xyz, wo, sigma_t, source)

        cos_o = (normal * wo).sum(-1, keepdim=True)
        radiance = torch.exp(self.log_gain) * self._fresnel_transmittance(cos_o) * (single + multiple)

        light_depth, _ = self._light_depth(xyz, light_pos)
        sigma_mean = sigma_t.mean(-1, keepdim=True).detach()
        T_light = torch.exp(-sigma_mean * light_depth[:, None])
        T_view = torch.exp(-sigma_mean * view_depth[:, None].detach())
        return radiance.clamp_min(0.0), T_light, T_view

    def forward(self, x, xyz, normal, wo, scales, light_pos):
        self._update_domain(xyz, normal, scales)
        transport = self._transport if self.training else self._graphed
        return transport(x, xyz, normal, wo, scales, light_pos)
