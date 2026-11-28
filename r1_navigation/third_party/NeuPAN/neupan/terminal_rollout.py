"""Short terminal trajectory optimization. Final verification stays in NeuPAN."""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import minimize


class _SearchExpired(Exception):
    pass


def refine_terminal_controls(state, goal, measured, seed, points, point_error, *,
                             footprint, limits, step_limit, dt, xy_limit, yaw_limit,
                             pose_error, timing_error, deadline, previous_change=None, turn_sign=0.):
    """Optimize signed linear and angular speeds within the drive limits."""
    if not points.shape[1] or seed.shape[1] < 3:
        return None
    direction = float(np.sign(seed[0, np.argmax(np.abs(seed[0]))]))
    if direction == 0.:
        return None

    initial = state.ravel()
    target = goal.ravel()
    velocity = measured.ravel()
    reach = float(np.linalg.norm(footprint, axis=0).max())
    lower, upper = footprint.min(axis=1), footprint.max(axis=1)
    half, center = (upper - lower) / 2., (upper + lower) / 2.
    total = seed.shape[1]
    subdivisions = 2
    step = dt / subdivisions
    rate_margin = timing_error + step / 2.
    basis = np.repeat(np.eye(total), subdivisions, axis=0)
    turn_jac = step * basis
    yaw_jac = np.vstack((np.zeros((1, total)), np.cumsum(turn_jac, axis=0)))
    mid_jac = yaw_jac[:-1] + turn_jac / 2.
    delta_jac = np.eye(total) - np.eye(total, k=-1)
    weights = np.array([[.9], [1.]])
    change_offset = np.zeros((2, 1)) if previous_change is None else np.asarray(previous_change).reshape(2, 1)
    # A change in acceleration is felt even if consecutive velocities
    # satisfy the drive's acceleration bounds.
    jerk_jac = delta_jac @ delta_jac
    if previous_change is None:
        jerk_jac = jerk_jac[1:]
    backward_weight = .15
    jerk_weight = .80
    # Penalize the largest changes disproportionately near the drive limit.
    peak_scale = .25 / step_limit[0] ** 2
    row_indices = np.arange(yaw_jac.shape[0])
    cached = None
    feasible = None

    def check_deadline():
        if deadline is not None and time.monotonic() >= deadline:
            raise _SearchExpired

    def motion_cost(u, changes):
        jerk = (np.diff(changes, axis=1) if previous_change is None else
                np.diff(np.column_stack((change_offset, changes)), axis=1))
        against_turn = np.minimum(turn_sign * u[1], 0.)
        base = np.sum(weights * changes ** 2) + .04 * np.sum(u ** 2)
        return float(base + jerk_weight * np.sum(weights * jerk ** 2)
                     + backward_weight * np.sum(against_turn ** 2) + peak_scale * np.sum(changes[0] ** 4))

    sweep_count = yaw_jac.shape[0]
    sweep = slice(2 * total + 1, 2 * total + sweep_count)
    reserve_weight = 2.

    def cost(values):
        u = values.reshape(2, total)
        bound, _ = evaluate(values)
        reserve_gap = np.minimum(bound[sweep] - pose_error, 0.)
        return (motion_cost(u, np.diff(np.column_stack((velocity, u)), axis=1))
                + reserve_weight * np.sum(reserve_gap ** 2))

    def cost_jac(values):
        u = values.reshape(2, total)
        changes = np.diff(np.column_stack((velocity, u)), axis=1)
        jerk = (np.diff(changes, axis=1) if previous_change is None else
                np.diff(np.column_stack((change_offset, changes)), axis=1))
        gradient = 2. * weights * ((changes @ delta_jac) + jerk_weight * (jerk @ jerk_jac)) + .08 * u
        gradient[0] += 4. * peak_scale * (changes[0] ** 3 @ delta_jac)
        gradient[1] += 2. * backward_weight * turn_sign * np.minimum(turn_sign * u[1], 0.)
        bound, jac = evaluate(values)
        reserve_gap = np.minimum(bound[sweep] - pose_error, 0.)
        return gradient.ravel() + 2. * reserve_weight * (reserve_gap @ jac[sweep])

    def evaluate(values):
        nonlocal cached, feasible
        check_deadline()
        if cached is not None and np.array_equal(values, cached[0]):
            return cached[1:]
        u = values.reshape(2, total)
        changes = np.diff(np.column_stack((velocity, u)), axis=1)
        v, w = np.repeat(u, subdivisions, axis=1)
        d_yaw = w * step
        yaw = initial[2] + np.r_[0., np.cumsum(d_yaw)]
        mid = yaw[:-1] + d_yaw / 2.
        factor = np.sinc(d_yaw / (2. * np.pi))
        half_turn = d_yaw / 2.
        df = np.divide(half_turn * np.cos(half_turn) - np.sin(half_turn), 2. * half_turn ** 2,
                       out=-d_yaw / 12., where=np.abs(half_turn) > 1.e-5)
        travel = v * step * factor
        travel_v = (step * factor)[:, None] * basis
        travel_w = (v * step * df)[:, None] * turn_jac
        mid_cos, mid_sin = np.cos(mid), np.sin(mid)
        dx = travel * mid_cos
        dy = travel * mid_sin
        x = initial[0] + np.r_[0., np.cumsum(dx)]
        y = initial[1] + np.r_[0., np.cumsum(dy)]
        dx_v = mid_cos[:, None] * travel_v
        dy_v = mid_sin[:, None] * travel_v
        dx_w = mid_cos[:, None] * travel_w - dy[:, None] * mid_jac
        dy_w = mid_sin[:, None] * travel_w + dx[:, None] * mid_jac
        zero = np.zeros((1, 2 * total))
        x_jac = np.vstack((zero, np.cumsum(np.column_stack((dx_v, dx_w)), axis=0)))
        y_jac = np.vstack((zero, np.cumsum(np.column_stack((dy_v, dy_w)), axis=0)))

        px, py = points[0] - x[:, None], points[1] - y[:, None]
        c, s = np.cos(yaw), np.sin(yaw)
        local_x = c[:, None] * px + s[:, None] * py - center[0]
        local_y = -s[:, None] * px + c[:, None] * py - center[1]
        q = np.stack((np.abs(local_x) - half[0], np.abs(local_y) - half[1]), axis=-1)
        outside = np.maximum(q, 0.)
        outside_distance = np.linalg.norm(outside, axis=-1)
        signed = outside_distance + np.minimum(0., q.max(axis=-1))
        speed = np.abs(v) + reach * np.abs(w)
        padded_speed = np.r_[0., speed, 0.]
        speed_indices = row_indices + (padded_speed[1:] > padded_speed[:-1])
        clearance = signed - point_error - pose_error - padded_speed[speed_indices, None] * rate_margin
        near = clearance.argmin(axis=1)
        active_q = q[row_indices, near]
        active_d = outside_distance[row_indices, near]
        grad = np.eye(2)[active_q.argmax(axis=1)]
        grad = np.divide(outside[row_indices, near], active_d[:, None], out=grad, where=active_d[:, None] > 0.)
        active_x = local_x[row_indices, near]
        active_y = local_y[row_indices, near]
        gx, gy = (grad * np.sign(np.column_stack((active_x, active_y)))).T
        derivative = ((-gx * c + gy * s)[:, None] * x_jac + (-gx * s - gy * c)[:, None] * y_jac)
        derivative[:, total:] += (gx * (active_y + center[1]) - gy * (active_x + center[0]))[:, None] * yaw_jac
        speed_jac = np.column_stack((np.sign(v)[:, None] * basis, reach * np.sign(w)[:, None] * basis))
        derivative -= np.vstack((zero, speed_jac, zero))[speed_indices] * rate_margin

        dx_end, dy_end = x[-1] - target[0], y[-1] - target[1]
        position = math.hypot(dx_end, dy_end)
        angle = math.atan2(math.sin(yaw[-1] - target[2]), math.cos(yaw[-1] - target[2]))
        pos_jac = -(dx_end * x_jac[-1] + dy_end * y_jac[-1]) / max(position, 1.e-10)
        angle_jac = np.r_[np.zeros(total), -np.sign(angle) * yaw_jac[-1]]
        accel = step_limit[:, None] - np.abs(changes)
        v_step = -np.sign(changes[0, :, None]) * delta_jac
        w_step = -np.sign(changes[1, :, None]) * delta_jac
        zeros = np.zeros_like(delta_jac)
        jac = np.vstack((np.column_stack((v_step, zeros)), np.column_stack((zeros, w_step)),
                         derivative, pos_jac, angle_jac))
        bound = np.r_[accel.ravel(), clearance[row_indices, near], xy_limit - position, yaw_limit - abs(angle)]
        maximum = limits[:, None]
        within_limits = (np.all(np.abs(u) <= maximum + 1.e-7) and
                         np.all(direction * u[0] >= -1.e-7) and
                         np.max(np.abs(u[:, -1])) <= 1.e-7)
        if within_limits and bound.min() >= -1.e-7:
            reserve_gap = np.minimum(bound[sweep] - pose_error, 0.)
            score = motion_cost(u, changes) + reserve_weight * np.sum(reserve_gap ** 2)
            if feasible is None or score < feasible[0]:
                feasible = score, u.copy()
        cached = values.copy(), bound, jac
        return bound, jac

    v_limits = (0., limits[0]) if direction > 0 else (-limits[0], 0.)
    bounds = [v_limits] * (total - 1) + [(0., 0.)]
    bounds += [(-limits[1], limits[1])] * (total - 1) + [(0., 0.)]
    try:
        result = minimize(cost, seed.ravel(), jac=cost_jac, method="SLSQP", bounds=bounds,
                          constraints={"type": "ineq", "fun": lambda x: evaluate(x)[0],
                                       "jac": lambda x: evaluate(x)[1]},
                          options={"maxiter": 30, "ftol": 1.e-6})
        evaluate(result.x)
    except _SearchExpired:
        pass
    return feasible[1] if feasible is not None else None
