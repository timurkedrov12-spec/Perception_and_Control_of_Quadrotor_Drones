#!/usr/bin/env python3
"""Plot the estimated 2D ROS cloud. No inference, CBF or flight commands."""
import argparse
import threading

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import rospy
from sensor_msgs import point_cloud2
from sensor_msgs.msg import PointCloud2
import cvxpy as cp

MAX_SPEED = 0.15
D_OBS = 0.8
ALPHA = 1.0
K_ATT = 0.3
K_NEAR_OBSTACLES = 10

def filter_nearest_obstacles(current_pos, obstacles, k=K_NEAR_OBSTACLES):
    """Keep only the K closest obstacle samples to the drone to reduce CBF solve time."""
    if obstacles is None or obstacles.size == 0:
        return np.empty((0, 2), dtype=float)

    obstacles = np.asarray(obstacles, dtype=float)
    if obstacles.ndim == 1:
        obstacles = obstacles.reshape(1, -1)
    if obstacles.shape[0] <= k or k <= 0:
        return obstacles[:, :2]

    rel = obstacles[:, :2] - np.asarray(current_pos[:2], dtype=float)
    dists = np.linalg.norm(rel, axis=1)
    keep_idx = np.argsort(dists)[:k]
    return obstacles[keep_idx, :2]

def cbf_controller(current_pos, goal_pos, obstacles, k_att=K_ATT, d_obs=D_OBS, alpha=ALPHA, max_speed=MAX_SPEED):
    """TODO: Implement the CBF controller logic yourself.

    Student task:
      1. Prepare the obstacle list from the input data.
      2. Build the nominal goal-seeking velocity.
      3. Add safety constraints using the CBF idea.
      4. Solve the optimization problem and return the final safe command.

    Keep the implementation in the 2D plane only.
    """
    current_pos = np.asarray(current_pos, dtype=float)
    goal_pos = np.asarray(goal_pos, dtype=float)

    if current_pos.shape[0] < 2:
        raise ValueError('current_pos must contain at least [x, y].')
    if goal_pos.shape[0] < 2:
        raise ValueError('goal_pos must contain at least [x, y].')

    # Student task - prepare the obstacle data.
    # Example: obstacles = np.asarray(obstacles, dtype=float)
    # Handle empty data and keep only the nearby obstacles you want to consider
    # To avoid excessive computation, you can filter the obstacles to only 
    # the closest K points with filter_nearest_obstacles() function.
    obstacles = np.asarray(obstacles, dtype=float)
    obstacles = filter_nearest_obstacles(current_pos, obstacles, k=K_NEAR_OBSTACLES)

    # Student task - define the goal-attraction term.
    v_des = k_att * (goal_pos[:2] - current_pos[:2])


    # Student task - form the CBF optimization.
    # Create the decision variable, objective, and constraints for the barrier problem.
    v = cp.Variable(2)  # Decision variable for the velocity command
    cost = cp.Minimize(cp.sum_squares(v - v_des)) # Objective function to minimize the difference from v_des
    constraints = [] # List of constraints to enforce safety with respect to obstacles
    
    # Add the CBF constraints for each nearby obstacle.
    for obs in obstacles:

        relative = current_pos[:2] - obs[:2]

        distance = np.linalg.norm(relative)

        h = distance - d_obs

        grad_h = relative / (distance + 1e-9)

        constraints.append(grad_h @ v + alpha * h >= 0)

        rospy.loginfo_throttle(
        1.0,
        "Drone: %s | Obstacle: %s | Gradient: %s",
        np.round(current_pos[:2], 2),
        np.round(obs[:2], 2),
        np.round(grad_h, 2)
        )   
        # Compute the relative position and distance to the obstacle
        # Formulate the CBF constraint and append it to the constraints list
     
    # Solve the optimization and recover the final safe velocity.
    if constraints:
        #problem = cp.Problem(cp.Minimize(cost), constraints)
        problem = cp.Problem(cost, constraints)
        try:
            problem.solve(solver=cp.ECOS, verbose=False)
        except Exception:
            problem.solve(solver=cp.SCS, verbose=False)
        if v.value is not None:
            u = np.asarray(v.value, dtype=float).reshape(2)
        else:
            rospy.logerr("CBF optimization failed!")
            u = np.zeros(2)
    else:
        u = v_des.copy()

    # Enforce the speed limit.
    norm = np.linalg.norm(u)
    if norm > max_speed and norm > 1e-12:
        u = (u / norm) * max_speed

    rospy.loginfo_throttle(
    1.0,
    "v_des=%s | v_safe=%s",
    np.round(v_des, 3),
    np.round(u, 3)
    )
    return u

class CloudPlot:
    def __init__(self, topic='/bebop/depth/points_2d', max_age=1.0, extent=6.0):
        if max_age <= 0 or extent <= 0 or not np.isfinite([max_age, extent]).all():
            raise ValueError('max_age and extent must be finite and positive')
        self.max_age = max_age
        self.lock = threading.Lock()
        self.latest = None
        self.sequence = 0
        self.fig, self.ax = plt.subplots()
        self.ax.set(xlabel='x forward (m)', ylabel='y left (m)',
                    xlim=(-extent / 3, extent), ylim=(-extent * 2 / 3, extent * 2 / 3),
                    title='2D obstacles relative to the drone (base_link)')
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.grid(True)
        self.ax.axhline(0, color='gray', linewidth=0.5)
        self.ax.axvline(0, color='gray', linewidth=0.5)
        self.scatter = self.ax.scatter([], [], s=10, c='tomato', label='Obstacles')
        self.ax.plot(0, 0, 'k>', markersize=10, label='Drone')
        self.current_pos = np.array([0.0, 0.0])
        self.goal_pos = np.array([2.0, 0.0])

        self.ax.scatter(
            self.goal_pos[0],
            self.goal_pos[1],
            color='green',
            label='Goal'
        )

        self.nominal_arrow = self.ax.quiver(
            0, 0,
            0, 0,
            angles='xy',
            scale_units='xy',
            scale=0.2,
            color='green',
            label='Nominal velocity'
        )


        self.cbf_arrow = self.ax.quiver(
            0, 0,
            0, 0,
            angles='xy',
            scale_units='xy',
            scale=0.2,
            color='red',
            label='CBF velocity'
        )

        self.safety_circle = plt.Circle(
            (0, 0),
            D_OBS,
            color='blue',
            fill=False,
            linestyle='--',
            label='Safety radius'
        )

        self.ax.add_patch(self.safety_circle)

        self.status = self.ax.text(.02, .98, 'Waiting for cloud', transform=self.ax.transAxes,
                                   va='top')
        self.ax.legend(loc='lower left')
        self.sub = rospy.Subscriber(topic, PointCloud2, self.on_cloud, queue_size=1)

    def on_cloud(self, message):
        try:
            if message.header.frame_id.lstrip('/') != 'base_link':
                raise ValueError('Expected base_link; transform the cloud before plotting')
            points = np.asarray(list(point_cloud2.read_points(
                message, field_names=('x', 'y', 'z'), skip_nans=True)),
                dtype=float).reshape(-1, 3)
            points = points[np.isfinite(points).all(axis=1)]
            if len(points) and np.any(np.abs(points[:, 2]) > 1e-3):
                raise ValueError('Expected a flattened 2D cloud with z = 0')
            error = ''
        except Exception as exc:
            points, error = np.empty((0, 3)), str(exc)
        # ROS callbacks only store data; all Matplotlib calls run on the GUI thread.
        with self.lock:
            self.sequence += 1
            self.latest = (points[:, :2], message.header.stamp, error, self.sequence)

    def update(self, _event):
        if rospy.is_shutdown():
            plt.close(self.fig)
            return None
        with self.lock:
            latest = self.latest
        points = None
        status = 'Waiting for /bebop/depth/points_2d'
        if latest is not None:
            xy, stamp, error, sequence = latest
            age = (rospy.Time.now() - stamp).to_sec()
            if error:
                status = error
            elif stamp == rospy.Time() or not -0.05 <= age < self.max_age:
                status = 'Cloud stale or timestamp invalid'
            elif not len(xy):
                status = 'Empty cloud: geometry unknown'
            else:
                points = xy
                status = '%d points | image age %.2f s' % (len(xy), age)
        self.scatter.set_offsets(np.empty((0, 2)) if points is None else points)

        if points is not None:

            v_des = K_ATT * (self.goal_pos - self.current_pos)

            v_safe = cbf_controller(
                self.current_pos,
                self.goal_pos,
                points
            )

            v_nominal = v_des.copy()

            norm = np.linalg.norm(v_nominal)

            if norm > MAX_SPEED:
                v_nominal = v_nominal / norm * MAX_SPEED

            self.nominal_arrow.set_UVC(
                v_nominal[0],
                v_nominal[1]
            )

            self.cbf_arrow.set_UVC(
                v_safe[0],
                v_safe[1]
            )

            distances = np.linalg.norm(
                points - self.current_pos,
                axis=1
            )

            min_distance = np.min(distances)

            status += (
                f"\nMin distance: {min_distance:.2f} m"
                f"\nNominal speed: {np.linalg.norm(v_nominal):.3f} m/s"
                f"\nCBF speed: {np.linalg.norm(v_safe):.3f} m/s"
            )

        else:
            self.nominal_arrow.set_UVC(0, 0)
            self.cbf_arrow.set_UVC(0, 0)

        self.status.set_text(status)

        return points
    
    def run(self):
        self.animation = FuncAnimation(self.fig, self.update, interval=100, blit=False,
                                       cache_frame_data=False)
        plt.show()
        rospy.signal_shutdown('Plot closed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--topic', default='/bebop/depth/points_2d')
    parser.add_argument('--max-age', type=float, default=1.0)
    parser.add_argument('--extent', type=float, default=6.0)
    args = parser.parse_args(rospy.myargv()[1:])
    rospy.init_node('plot_cloud_2d', anonymous=True)
    CloudPlot(args.topic, args.max_age, args.extent).run()


if __name__ == '__main__':
    main()
