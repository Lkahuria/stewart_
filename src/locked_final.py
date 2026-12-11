import rclpy
import numpy as np

from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

from utils.TransformHelpers import *
from KinematicChain import KinematicChain


class TrajectoryNode(Node):
    # Initialization
    def __init__(self, name):
        # Initialize the ROS2 node.
        super().__init__(name)

        # Define the joint names for each leg that matches the URDF.
        self.legjointnames = [
            ['Revolute_1', 'Revolute_9', 'Slider_13', 'Revolute_19', 'Revolute_26', 'Revolute_29'], #leg1
            ['Revolute_4', 'Revolute_10', 'Slider_14', 'Revolute_20', 'Revolute_35', 'Revolute_36'],#leg2
            ['Revolute_6', 'Revolute_11', 'Slider_15', 'Revolute_21', 'Revolute_33', 'Revolute_34'],#leg3
            ['Revolute_5', 'Revolute_12', 'Slider_16', 'Revolute_24', 'Revolute_27', 'Revolute_32'],#leg4
            ['Revolute_3', 'Revolute_8', 'Slider_17', 'Revolute_23', 'Revolute_28', 'Revolute_31'], #leg5
            ['Revolute_2', 'Revolute_7', 'Slider_18', 'Revolute_22', 'Revolute_25', 'Revolute_30']  #leg6
        ]
        # Define the tip frame of each leg.
        self.tipframes = ['J1B_1', 'J2B1', 'J3B1',
                          'J4B1', 'J5B1', 'J6B1']

        # Create the six kinematic chains.
        self.chains = []

        for i in range(6):
            self.chains.append(KinematicChain(
                self, 'base_link', self.tipframes[i],
                self.legjointnames[i]))

        # Initial joint positions and velocities.
        self.qc = np.zeros(36)
        self.qcdot = np.zeros(36)

        # Initialize time and time step.
        self.t = 0
        self.dt = 0.01

        # Calculate the initial positions and orientations.
        p0, R0, J0 = self.fkin(self.qc)

        # Store the initial position and orientation of Leg 6
        # as the reference for the desired platform movement.
        self.pstart = p0[5]
        self.Rstart = R0[5]

        # Store initial relative positions and orientations
        # of Legs 1-5 with respect to Leg 6 in Leg 6's frame.
        # These relationships remain constant as the platform moves.
        self.relpos = []
        self.relorient = []

        # Express initial offsets and orientations in Leg 6's frame.
        for i in range(5):
            self.relpos.append(R0[5].T @ (p0[i] - p0[5]))
            self.relorient.append(R0[5].T @ R0[i])

        # Combine all joint names into one list.
        self.jointnames = []

        for names in self.legjointnames:
            self.jointnames.extend(names)

        # Create the publisher and timer.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.timer = self.create_timer(self.dt, self.update)

    # Defining the forward kinematics for each of the six legs.
    def fkin(self, q):

        p = []
        R = []
        J = []

        for i in range(6):
            qi = q[6*i:6*i+6]

            (pi, Ri, Jv, Jw) = self.chains[i].fkin(qi)


            p.append(pi)
            R.append(Ri)
            J.append(np.vstack((Jv, Jw)))

        return p, R, J

    # Defining the 30x36 constraint matrix to ensure all legs are
    # attached to the platform.

    def constraint_jacobian(self, R, J):

        C = np.zeros((30, 36))

        for i in range(5):
            r = R[5] @ self.relpos[i]

            # Enforce linear velocity constraints.
            C[6*i:6*i+3, 6*i:6*i+6] = J[i][0:3, :]

            for j in range(6):
                C[6*i:6*i+3, 30+j] = -J[5][0:3, j] - cross(J[5][3:6, j], r)

            # Enforce angular velocity constraints.
            C[6*i+3:6*i+6, 6*i:6*i+6] = J[i][3:6, :]
            C[6*i+3:6*i+6, 30:36] = -J[5][3:6, :]

        return C

    def connection_error(self, p, R):

        # Store the current position and orientation errors.
        error = np.zeros(30)

        for i in range(5):

            # Want desired position and orientation of each leg tip.

            pd = p[5] + R[5] @ self.relpos[i]
            Rd = R[5] @ self.relorient[i]

            # Calculate position and orientation errors.

            error[6*i:6*i+3] = ep(pd, p[i])
            error[6*i+3:6*i+6] = eR(Rd, R[i])

        return error

    def ikin(self, C, J, error, Vd, locked=()):

        # Primary task Jacobian and reference velocity.
        P = np.vstack((C, np.eye(36)[list(locked), :]))
        xp = np.concatenate((10*error, np.zeros(len(locked))))

        # Primary task joint velocities.
        Pplus = np.linalg.pinv(P)
        qp = Pplus @ xp

        # Null-space projector.
        N = np.eye(36) - Pplus @ P

        # Secondary task Jacobian.
        D = np.zeros((6, 36))
        D[:, 30:36] = J[5]

        # Combine primary and secondary tasks.
        qdot = qp + N @ np.linalg.pinv(D @ N, rcond=1e-8) @ (Vd - D @ qp)

        return qdot

    def update(self):

        # Update time.

        self.t = self.t + self.dt

        # Calculate current forward kinematics.
        p, R, J = self.fkin(self.qc)

        # Chosen trajectory with testing with sinusoidal element to keep
        # platform moving continuously.
        s = 1-np.cos(self.t)
        ds = np.sin(self.t)

        pd = self.pstart + s*np.array([0.01, 0.01, 0.05])
        vd = ds*np.array([0.01, 0.01, 0.05])

        t = self.t
        a = 0.06*s
        ad = 0.06*ds

        alpha = a*np.cos(t)
        beta = a*np.sin(t)
        gamma = 0.5*a

        Rd = Rotx(alpha) @ Roty(beta) @ Rotz(gamma) @ self.Rstart

        wd = np.array([ad*np.cos(t)-a*np.sin(t), 0, 0]) + \
             Rotx(alpha) @ np.array([0, ad*np.sin(t)+a*np.cos(t), 0]) + \
             Rotx(alpha) @ Roty(beta) @ np.array([0, 0, 0.5*ad])

        Vd = np.concatenate((vd + 10*ep(pd, p[5]),
                             wd + 10*eR(Rd, R[5])))

        # Update constraint Jacobian and calculate new errors.
        C = self.constraint_jacobian(R, J)
        error = self.connection_error(p, R)

        # Calculate joint velocities and update joint positions.

        locked_names = ['Revolute_2','Slider_18', 'Slider_13', 'Revolute_30', 'Revolute_22', 'Revolute_7']
        locked = tuple(self.jointnames.index(name) for name in locked_names) if self.t >= np.pi/2 else ()

        self.qcdot = self.ikin(C, J, error, Vd, locked)
        self.qc = self.qc + self.qcdot * self.dt

        # Publish updated joint positions and velocities.

        header = Header(stamp = self.get_clock().now().to_msg(),
                        frame_id='base_link')

        self.pubjoint.publish(JointState(
            header=header,
            name=self.jointnames,
            position=self.qc.tolist(),
            velocity=self.qcdot.tolist()))

def main(args=None):

    # Initialize ROS2.
    rclpy.init(args=args)

    # Initialize the trajectory node.
    trajectory = TrajectoryNode('trajectory')

    # Keep the node running.
    rclpy.spin(trajectory)

    # Shut down ROS2.
    trajectory.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
