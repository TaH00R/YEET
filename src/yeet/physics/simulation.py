from dataclasses import replace
from math import ceil, hypot, isfinite

from yeet.physics.contact import (
    correct_penetration,
    resolve_contact,
)
from yeet.physics.rigid_body import BodyShape
from yeet.physics.rigid_broadphase import sweep_and_prune
from yeet.physics.rigid_collision import collide_bodies
from yeet.physics.simulation_config import SimulationConfig
from yeet.physics.simulation_state import (
    BodySnapshot,
    CollisionEvent,
    SimulationResult,
    SimulationSnapshot,
    SimulationStep,
)


class SimulationWorld:
    def __init__(self, bodies=(), config=None):
        self.config = config or SimulationConfig()
        self.time = 0.0
        self._bodies = {}

        for body in bodies:
            self.add_body(body)

    @property
    def bodies(self):
        return tuple(self._bodies[identifier] for identifier in sorted(self._bodies))

    @property
    def dynamic_bodies(self):
        return tuple(body for body in self.bodies if not body.static)

    def body(self, identifier):
        return self._bodies[identifier]

    def add_body(self, body):
        if body.identifier in self._bodies:
            raise ValueError("Duplicate body identifier")

        if body.static and (body.velocity.length > 0 or body.angular_velocity != 0):
            raise ValueError("Static body must be stationary")

        self._bodies[body.identifier] = replace(body)

    def remove_body(self, identifier):
        return self._bodies.pop(identifier)

    def clone(self):
        world = SimulationWorld(self.bodies, self.config)
        world.time = self.time
        return world

    def snapshot(self):
        bodies = tuple(BodySnapshot.from_body(body) for body in self.bodies)

        kinetic = sum(body.kinetic_energy for body in self.dynamic_bodies)

        potential = sum(
            body.mass * self.config.gravity * body.position.y
            for body in self.dynamic_bodies
        )

        return SimulationSnapshot(
            time=self.time,
            bodies=bodies,
            kinetic_energy=kinetic,
            potential_energy=potential,
        )

    def substep_count(self, duration):
        if not isfinite(duration) or duration <= 0:
            raise ValueError("Invalid simulation duration")

        if not self.config.adaptive_substeps:
            return 1, False

        dynamic = self.dynamic_bodies

        if not dynamic:
            return 1, False

        minimum_feature = min(min(body.width, body.height) for body in self.bodies)

        maximum_travel = 0.0

        for body in dynamic:
            radius = (
                body.radius
                if body.shape is BodyShape.CIRCLE
                else hypot(body.width, body.height) / 2
            )

            linear = body.velocity.length * duration

            gravity = 0.5 * self.config.gravity * duration**2

            rotation = abs(body.angular_velocity) * radius * duration

            maximum_travel = max(
                maximum_travel,
                linear + gravity + rotation,
            )

        allowed = minimum_feature * self.config.travel_fraction

        requested = max(1, ceil(maximum_travel / allowed))

        return (
            min(requested, self.config.max_substeps),
            requested > self.config.max_substeps,
        )

    def detect_manifolds(self):
        pairs = sweep_and_prune(self.bodies)
        manifolds = []

        for first, second in pairs:
            manifold = collide_bodies(first, second)

            if manifold is not None:
                manifolds.append(manifold)

        return tuple(manifolds), len(pairs)

    def _integrate(self, duration):
        for body in self.dynamic_bodies:
            body.integrate(
                gravity=self.config.gravity,
                dt=duration,
            )

    def _solve_velocities(self, manifolds, event_time):
        events = []

        contacts = tuple(
            contact for manifold in manifolds for contact in manifold.contacts()
        )

        for iteration in range(self.config.velocity_iterations):
            changed = False

            ordered = contacts if iteration % 2 == 0 else reversed(contacts)

            for contact in ordered:
                result = resolve_contact(
                    contact,
                    restitution_threshold=(self.config.restitution_threshold),
                )

                if result.normal_impulse > 1e-8:
                    changed = True

                if (
                    result.normal_impulse <= 0
                    or result.normal_impulse < self.config.event_impulse_threshold
                ):
                    continue

                events.append(
                    CollisionEvent(
                        first_id=contact.first.identifier,
                        second_id=contact.second.identifier,
                        time=event_time,
                        point=contact.point,
                        normal=contact.normal,
                        approach_speed=result.approach_speed,
                        normal_impulse=result.normal_impulse,
                        friction_impulse=result.friction_impulse,
                        dissipated_energy=result.dissipated_energy,
                    )
                )

            if not changed:
                break

        return tuple(events)

    def _solve_positions(self):
        for _ in range(self.config.position_iterations):
            manifolds, _ = self.detect_manifolds()
            corrected = False

            for manifold in manifolds:
                if manifold.penetration <= self.config.penetration_slop:
                    continue

                correct_penetration(
                    manifold.contacts()[0],
                    percentage=self.config.correction_percentage,
                    slop=self.config.penetration_slop,
                )

                corrected = True

            if not corrected:
                break

    def step(self, duration=None):
        if duration is None:
            duration = self.config.timestep

        if not isfinite(duration) or duration <= 0:
            raise ValueError("Invalid simulation duration")

        substeps, limit_reached = self.substep_count(duration)
        dt = duration / substeps

        candidate_pairs = 0
        manifold_count = 0
        contact_points = 0
        maximum_penetration = 0.0
        events = []
        started = self.time

        for index in range(substeps):
            self._integrate(dt)
            manifolds, pairs = self.detect_manifolds()

            candidate_pairs += pairs
            manifold_count += len(manifolds)

            contact_points += sum(len(manifold.points) for manifold in manifolds)

            maximum_penetration = max(
                maximum_penetration,
                max(
                    (manifold.penetration for manifold in manifolds),
                    default=0.0,
                ),
            )

            event_time = started + (index + 1) * dt

            events.extend(self._solve_velocities(manifolds, event_time))

            if manifolds:
                self._solve_positions()

        self.time = started + duration

        return SimulationStep(
            time=self.time,
            duration=duration,
            substeps=substeps,
            candidate_pairs=candidate_pairs,
            manifolds=manifold_count,
            contact_points=contact_points,
            maximum_penetration=maximum_penetration,
            substep_limit_reached=limit_reached,
            events=tuple(events),
        )

    def simulate(self, duration, *, on_step=None):
        if not isfinite(duration) or duration < 0:
            raise ValueError("Invalid simulation duration")

        initial = self.snapshot()
        end = self.time + duration

        steps = 0
        substeps = 0
        candidate_pairs = 0
        manifolds = 0
        maximum_penetration = 0.0
        limit_reached = False
        events = []

        while end - self.time > 1e-10:
            dt = min(
                self.config.timestep,
                end - self.time,
            )

            result = self.step(dt)

            steps += 1
            substeps += result.substeps
            candidate_pairs += result.candidate_pairs
            manifolds += result.manifolds

            maximum_penetration = max(
                maximum_penetration,
                result.maximum_penetration,
            )

            limit_reached = limit_reached or result.substep_limit_reached

            events.extend(result.events)

            if on_step is not None:
                on_step(self, result)

        return SimulationResult(
            initial=initial,
            final=self.snapshot(),
            steps=steps,
            substeps=substeps,
            candidate_pairs=candidate_pairs,
            manifolds=manifolds,
            maximum_penetration=maximum_penetration,
            substep_limit_reached=limit_reached,
            events=tuple(events),
        )
