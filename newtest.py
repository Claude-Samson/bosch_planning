import yaml
import datetime
import torch
import argparse
import warnings
from tqdm import tqdm
from planner0710 import Planner
from common_utils import *
warnings.filterwarnings("ignore") 
import numpy as np

# from nuplan.planning.simulation.planner.idm_planner import IDMPlanner
# from nuplan.planning.simulation.planner.simple_planner import SimplePlanner
# from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
# from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
# from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
# from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioMapping
# from nuplan.planning.simulation.callback.simulation_log_callback import SimulationLogCallback
# from nuplan.planning.simulation.callback.metric_callback import MetricCallback
# from nuplan.planning.simulation.callback.multi_callback import MultiCallback
# from nuplan.planning.simulation.main_callback.metric_aggregator_callback import MetricAggregatorCallback
# from nuplan.planning.simulation.main_callback.metric_file_callback import MetricFileCallback
# from nuplan.planning.simulation.main_callback.multi_main_callback import MultiMainCallback
# from nuplan.planning.simulation.main_callback.metric_summary_callback import MetricSummaryCallback
# from nuplan.planning.simulation.observation.tracks_observation import TracksObservation
# from nuplan.planning.simulation.observation.idm_agents import IDMAgents
# from nuplan.planning.simulation.controller.perfect_tracking import PerfectTrackingController
# from nuplan.planning.simulation.controller.log_playback import LogPlaybackController
# from nuplan.planning.simulation.controller.two_stage_controller import TwoStageController
# from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
# from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
# from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import StepSimulationTimeController
# from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
# from nuplan.planning.simulation.simulation import Simulation
# from nuplan.planning.simulation.simulation_setup import SimulationSetup
# from nuplan.planning.nuboard.nuboard import NuBoard
# from nuplan.planning.nuboard.base.data_class import NuBoardFile
# from nuplan.planning.training.preprocessing.utils.agents_preprocessing import (
#     sampled_past_ego_states_to_tensor,
#     sampled_past_timestamps_to_tensor
# )

import os
import math
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
from data_utils import *
from trajectory_tree_planner import *
from common_utils import get_filter_parameters, get_scenario_map

from nuplan.planning.utils.multithreading.worker_pool import Task




class TestSimulationDataExtractor:
    def __init__(self, scenario, num_agents):
        self.scenario = scenario
        self.map_api = scenario.map_api
        self.num_agents = num_agents
        self.past_time_horizon = 2  # seconds
        self.future_time_horizon = 8  # seconds
        self.num_past_poses = 10 * self.past_time_horizon
        self.num_future_poses = 10 * self.future_time_horizon
        self._map_features = ['LANE', 'ROUTE_LANES', 'CROSSWALK'] # name of map features to be extracted.
        self._max_elements = {'LANE': 40, 'ROUTE_LANES': 10, 'CROSSWALK': 5} # maximum number of elements to extract per feature layer.
        self._max_points = {'LANE': 50, 'ROUTE_LANES': 50, 'CROSSWALK': 30} # maximum number of points per feature to extract per feature layer.
        self._radius = 80 # [m] query radius scope relative to the current pose.
        self._interpolation_method = 'linear' # Interpolation method to apply when interpolating to maintain fixed size map elements.

    def get_ego_agent(self):
        self.anchor_ego_state = self.scenario.initial_ego_state
        
        past_ego_states = self.scenario.get_ego_past_trajectory(
            iteration=0, num_samples=self.num_past_poses, time_horizon=self.past_time_horizon
        )

        sampled_past_ego_states = list(past_ego_states) + [self.anchor_ego_state]
        past_ego_states_tensor = sampled_past_ego_states_to_tensor(sampled_past_ego_states)

        past_time_stamps = list(
            self.scenario.get_past_timestamps(
                iteration=0, num_samples=self.num_past_poses, time_horizon=self.past_time_horizon
            )
        ) + [self.scenario.start_time]

        past_time_stamps_tensor = sampled_past_timestamps_to_tensor(past_time_stamps)

        return past_ego_states_tensor, past_time_stamps_tensor

    def get_neighbor_agents(self):
        present_tracked_objects = self.scenario.initial_tracked_objects.tracked_objects
        past_tracked_objects = [
            tracked_objects.tracked_objects
            for tracked_objects in self.scenario.get_past_tracked_objects(
                iteration=0, time_horizon=self.past_time_horizon, num_samples=self.num_past_poses
            )
        ]

        sampled_past_observations = past_tracked_objects + [present_tracked_objects]
        past_tracked_objects_tensor_list, past_tracked_objects_types = \
            sampled_tracked_objects_to_tensor_list2(sampled_past_observations)

        return past_tracked_objects_tensor_list, past_tracked_objects_types


    def get_map(self):        
        ego_state = self.scenario.initial_ego_state
        ego_coords = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
        route_roadblock_ids = self.scenario.get_route_roadblock_ids()
        traffic_light_data = self.scenario.get_traffic_light_status_at_iteration(0)

        coords, traffic_light_data = get_neighbor_vector_set_map(
            self.map_api, self._map_features, ego_coords, self._radius, route_roadblock_ids, traffic_light_data
        )

        vector_map = map_process(ego_state.rear_axle, coords, traffic_light_data, self._map_features, 
                                 self._max_elements, self._max_points, self._interpolation_method)

        return vector_map
    def get_ego_agent_future(self):
        current_absolute_state = self.scenario.initial_ego_state

        trajectory_absolute_states = self.scenario.get_ego_future_trajectory(
            iteration=0, num_samples=self.num_future_poses, time_horizon=self.future_time_horizon
        )

        # Get all future poses of the ego relative to the ego coordinate system
        trajectory_relative_poses = convert_absolute_to_relative_poses(
            current_absolute_state.rear_axle, [state.rear_axle for state in trajectory_absolute_states]
        )

        return trajectory_relative_poses
    
    def get_neighbor_agents_future(self, agent_index):
        current_ego_state = self.scenario.initial_ego_state
        present_tracked_objects = self.scenario.initial_tracked_objects.tracked_objects

        # Get all future poses of of other agents
        future_tracked_objects = [
            tracked_objects.tracked_objects
            for tracked_objects in self.scenario.get_future_tracked_objects(
                iteration=0, time_horizon=self.future_time_horizon, num_samples=self.num_future_poses
            )
        ]

        sampled_future_observations = [present_tracked_objects] + future_tracked_objects
        future_tracked_objects_tensor_list, _ = sampled_tracked_objects_to_tensor_list2(sampled_future_observations)
        agent_futures = agent_future_process(current_ego_state, future_tracked_objects_tensor_list, self.num_agents, agent_index)

        return agent_futures
    


    def save_to_disk(self, dir, data):
        np.savez(f"{dir}/{data['map_name']}_{data['token']}.npz", **data)

    def work(self, save_dir, debug=False):

        map_name = self.scenario._map_name
        token = self.scenario.token
        self.scenario = self.scenario
        self.map_api = self.scenario.map_api

        # get agent past tracks
        ego_agent_past, time_stamps_past = self.get_ego_agent()
        neighbor_agents_past, neighbor_agents_types = self.get_neighbor_agents()
        ego_agent_past, neighbor_agents_past, neighbor_indices = \
                agent_past_process2(ego_agent_past, time_stamps_past, neighbor_agents_past, neighbor_agents_types, self.num_agents)

        # get vector set map
        vector_map = self.get_map()

        # get agent future tracks
        ego_agent_future = self.get_ego_agent_future()
        neighbor_agents_future = self.get_neighbor_agents_future(neighbor_indices)

    

        # gather data
        data = {"map_name": map_name, "token": token, "ego_agent_past": ego_agent_past, "ego_agent_future": ego_agent_future, 
                "neighbor_agents_past": neighbor_agents_past, "neighbor_agents_future": neighbor_agents_future}
        data.update(vector_map)

        # visualization
        if debug:
            self.plot_scenario(data)

        # save to disk
        # self.save_to_disk(save_dir, data)
        return data


