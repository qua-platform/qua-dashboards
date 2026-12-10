import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Literal
import threading, time, requests
from flask import url_for
import time

import dash_bootstrap_components as dbc

from dash import Dash, Input, Output, State, dcc, html, ctx, no_update
from dash.development.base_component import Component
from dash.exceptions import PreventUpdate

from qua_dashboards.core import BaseComponent
from qua_dashboards.video_mode.data_acquirers.base_data_acquirer import (
    BaseDataAcquirer,
)
from qua_dashboards.video_mode.tab_controllers.base_tab_controller import (
    BaseTabController,
)
from qua_dashboards.video_mode import data_registry
from qua_dashboards.video_mode.utils.data_utils import save_data
from qua_dashboards.video_mode.shared_viewer_component import SharedViewerComponent
from qua_dashboards.video_mode.tab_controllers.live_view_tab_controller import (
    LiveViewTabController,
)
from qua_dashboards.video_mode.tab_controllers.annotation_tab_controller import (
    AnnotationTabController,
)
from qua_dashboards.video_mode.tab_controllers.settings_tab_controller import (
    SettingsTabController,
)
from qua_dashboards.video_mode.tab_controllers.voltage_control_tab import (
    VoltageControlTabController,
)
from qua_dashboards.video_mode.utils.plot_utils import AVAILABLE_COLORS


logger = logging.getLogger(__name__)

__all__ = ["VideoModeComponent"]


class VideoModeComponent(BaseComponent):
    """
    Orchestrates the Video Mode UI.

    This component manages data acquisition, a shared viewer for displaying
    visualizations, and a set of tab controllers for different interaction modes.
    It utilizes a server-side data registry for efficient handling of large
    datasets, minimizing data transfer to and from the frontend.
    """

    _TABS_ID_SUFFIX = "control-tabs"
    _DATA_POLLING_INTERVAL_ID_SUFFIX = "data-polling-interval"
    _MAIN_STATUS_ALERT_ID_SUFFIX = "main-status-alert"

    # SUFFIX for the dcc.Store that holds a reference to the latest data
    # processed by the data acquirer.
    # Content: A dictionary like
    # `{"key": "key_in_registry", "version": "uuid_str"}`
    # or None/no_update. This store is always updated by the polling callback
    # when new data is available from the acquirer.
    LATEST_PROCESSED_DATA_STORE_SUFFIX = "latest-processed-data-store"

    # SUFFIX for the dcc.Store that holds the reference to the data to be displayed
    # in the shared viewer.
    # Content: A dictionary `{"key": "live_data" | "static_data_key", "version": "uuid_str"}`.
    # The key points to an entry in the data_registry.
    # "live_data" (data_registry.LIVE_DATA_KEY) for live streaming (base image + annotations).
    # "static_data_key" (e.g., STATIC_DATA_KEY from AnnotationTabController) for static
    # objects (base image + annotations).
    VIEWER_DATA_STORE_SUFFIX = "viewer-data-store"

    # SUFFIX for the dcc.Store that holds the data that describes
    # transient UI state needed for visualisation in the shared viewer, such as 
    # selected point to move, selected point for line, flag for showing labels.
    # Content: A dictionary `{"selected_point_to_move" = str, "selected_point_for_line" = str, "show_labels" = bool}`
    # This is used for updating the annotations in the figure: highlighting selected points, showing labels.
    VIEWER_UI_STATE_STORE_SUFFIX = "viewer-ui-state-store"

    # SUFFIX for the dcc.Store that holds configuration updates for the shared viewer's layout.
    # Content: A dictionary of Plotly layout updates (e.g., `{'clickmode': 'event+select'}`).
    # These updates are applied to the figure's layout.
    # Can also be an empty dictionary or dash.no_update.
    VIEWER_LAYOUT_CONFIG_STORE_SUFFIX = "viewer-layout-config-store"

    # SUFFIX for the dcc.Store that holds the color scale applied to heatmaps
    # in the shared viewer.
    # Content: A Plotly color scale name (e.g., "plasma").
    VIEWER_COLOR_SCALE_STORE_SUFFIX = "viewer-color-scale-store"

    DEFAULT_COMPONENT_ID = "video-mode-component"

    def __init__(
        self,
        data_acquirer: BaseDataAcquirer,
        save_path: str = None,
        tab_controllers: Optional[List[BaseTabController]] = None,
        default_tab_value: Optional[str] = None,
        component_id: str = DEFAULT_COMPONENT_ID,
        data_polling_interval_s: float = 0.1,
        layout_columns: int = 12,
        layout_rows: int = 10,
        shutdown_callback: Optional[callable] = None,
        voltage_control_tab: Optional[VoltageControlTabController] = None,
        color_scheme: str = "plasma",
        close_on_shutdown: Optional[Sequence[Callable[[], Any]]] = None,
        **kwargs: Any,
    ):
        """Initializes the VideoModeComponent.

        Args:
            data_acquirer: The data acquirer instance.
            tab_controllers: Optional list of ITabController instances.
                If None, default controllers (LiveView, Annotation, Settings) are used.
            default_tab_value: Value of the tab to be active by default.
            component_id: Unique ID for this component instance.
            data_polling_interval_s: Interval for polling data.
            layout_columns: Number of layout columns (for grid systems).
            color_scheme: The default plotly color scheme to use for the 2Dplot. This can be changed in the Settings Tab.
            shutdown_callback: Called last when the shutdown button is clicked, e.g. to stop the server.
            close_on_shutdown: Functions taking no arguments, called when the shutdown button is clicked,
                to close connections the dashboard does not manage itself (e.g. [qdac.close]).
                DACs connected through a QUAM machine with disconnect_from_external_source
                are closed automatically.
            **kwargs: Additional keyword arguments for BaseComponent.
        """
        super().__init__(component_id=component_id, **kwargs)
        self.layout_columns = layout_columns
        self.layout_rows = layout_rows
        if not isinstance(data_acquirer, BaseDataAcquirer):
            raise TypeError("data_acquirer must be an instance of BaseDataAcquirer.")
        self.save_path = save_path
        self.data_acquirer: BaseDataAcquirer = data_acquirer
        if color_scheme not in AVAILABLE_COLORS: 
            raise ValueError(f"Color scheme not in list of valid schemes. Received: {color_scheme}. Available: {AVAILABLE_COLORS}")
        self.color_scheme = color_scheme
        self.shared_viewer: SharedViewerComponent = SharedViewerComponent(
            component_id=f"{self.component_id}-shared-viewer"
        )
        self.shutdown_callback = shutdown_callback
        self.close_on_shutdown: List[Callable[[], Any]] = list(close_on_shutdown or [])
        self._last_pushed_seq: Optional[int] = None
        if hasattr(self.data_acquirer, "_plot_time_ms"): 
            self.data_acquirer._plot_time_ms = data_polling_interval_s*1000

        if tab_controllers is None:
            logger.info(
                f"No tab_controllers provided for {self.component_id}. "
                "Initializing with default LiveViewTabController and "
                "AnnotationTabController."
            )
            live_view_tab = LiveViewTabController(
                component_id=f"{self.component_id}-live-view-tab",
                data_acquirer=self.data_acquirer, 
                show_inner_loop_controls=False,
            )
            annotation_tab = AnnotationTabController(
                component_id=f"{self.component_id}-annotation-tab",
                data_acquirer = self.data_acquirer
            )
            settings_tab = SettingsTabController(
                component_id = f"{self.component_id}-settings-tab",
                data_acquirer=self.data_acquirer, 
                default_color_scheme = self.color_scheme,
            )
            self.tab_controllers: List[BaseTabController] = [
                live_view_tab,
                annotation_tab,
                settings_tab
            ]
        else:
            self.tab_controllers = tab_controllers
        
        if voltage_control_tab is not None: 
            self.tab_controllers.insert(1, voltage_control_tab)

        if not self.tab_controllers:
            logger.warning(
                f"VideoModeComponent ({self.component_id}) initialized with no "
                "tab controllers. The UI will lack tab-based interactions."
            )
            self._active_tab_value: str = "no-tabs-dummy"
        elif not all(isinstance(tc, BaseTabController) for tc in self.tab_controllers):
            raise TypeError(
                "All items in tab_controllers must implement ITabController."
            )
        else:
            for tc in self.tab_controllers:
                if tc.get_tab_value() == default_tab_value:
                    self._active_tab_value = tc.get_tab_value()
                    tc.is_active = True
                    break
            else:
                self._active_tab_value = self.tab_controllers[0].get_tab_value()
                self.tab_controllers[0].is_active = True

        self.data_polling_interval_ms: int = int(data_polling_interval_s * 1000)
        self._last_known_acquirer_status: str = "stopped"
        self._current_live_data_version: Optional[str] = None

        logger.info(
            f"VideoModeComponent '{self.component_id}' initialized with "
            f"Data Acquirer: {type(data_acquirer).__name__} and "
            f"{len(self.tab_controllers)} tab controllers. "
            f"Active tab: {self._active_tab_value}"
        )

    def _get_store_id(self, suffix: str) -> Dict[str, str]:
        """Generates a namespaced Dash component ID for internal stores."""
        return self._get_id(suffix)

    def get_layout(self) -> Component:
        """Generates the Dash layout for the VideoModeComponent."""
        logger.debug(f"Generating layout for VideoModeComponent '{self.component_id}'")

        tabs_children = []
        if not self.tab_controllers:
            tabs_children.append(
                dcc.Tab(
                    label="No Tabs Configured",
                    value="no-tabs-dummy",
                    children=[
                        html.Div(
                            "Please provide or configure tab controllers.",
                            style={"padding": "20px", "textAlign": "center"},
                        )
                    ],
                )
            )
        else:
            for tc in self.tab_controllers:
                tabs_children.append(
                    dcc.Tab(
                        label=tc.get_tab_label(),
                        value=tc.get_tab_value(),
                        id=self._get_id(f"tab-ctrl-wrapper-{tc.get_tab_value()}"),
                        children=[
                            html.Div(
                                tc.get_layout(),  # type: ignore
                                style={"padding": "10px"},
                                className="tab-controller-content-wrapper",
                            )
                        ],
                        # selected_className="dash-tab--selected",
                        className="dash-tab",
                    )
                )

        left_panel_controls = dcc.Tabs(
            id=self._get_id(self._TABS_ID_SUFFIX),
            value=self._active_tab_value,
            children=tabs_children,
            className="mb-3",
            # persistence=True, # Optional: persist active tab
            # persistence_type="session",
        )

        shutdown_button = html.Div([
            dbc.Button(
                "CLOSE", 
                id=self._get_id("shutdown-button"),
                color="danger", 
                size="sm", 
                style={"position": "fixed", "top": "10px", "zIndex": 9999}
            ), 
            html.Div(id=self._get_id("shutdown-output"))
        ])

        bottom_left_row = dbc.Row(
            [
                dbc.Col(
                    dbc.Button(
                        "Save Data",
                        id=self._get_id("save-button"),
                        color="success",
                        className="me-2",
                    ),
                    width=3,
                ),
                dbc.Col(
                    dbc.Button(
                        "Save QUAM State",
                        id=self._get_id("save-quam-button"),
                        color="info",
                        className="me-2",
                    ),
                    width=4,
                ),
                dbc.Col(
                    dcc.Input(
                        value = self.save_path,
                        id = self._get_id("save-quam-path"), 
                        className="form-control me-2 w-150",
                        debounce=True,
                        placeholder= r"C:/Users/ ... "
                    )
                )
            ],
            className="mb-3 g-2 justify-content-start",
        )
        notes_row = dbc.Row(
            dbc.Col(
                [
                    dbc.Label("Experiment Notes"), 
                    dbc.Textarea(
                        id = self._get_id("save-notes-textarea"), 
                        rows = 6, 
                        placeholder = "Add notes about this run (e.g. B_field = 10mT, temp = 20mK)", 
                        style = {"width": "100%", "minHeight": "200px"},
                    ),
                ], 
                width = 12,
            ), 
            className = "mb-3",
        )

        right_panel_viewer = self.shared_viewer.get_layout()

        shared_stores_for_layout = [
            dcc.Store(
                id=self._get_store_id(self.LATEST_PROCESSED_DATA_STORE_SUFFIX),
                data=None,
            ),
            dcc.Store(
                id=self._get_store_id(self.VIEWER_DATA_STORE_SUFFIX),
                data={"key": "live_data", "version": None},
            ),
            dcc.Store(
                id=self._get_store_id(self.VIEWER_UI_STATE_STORE_SUFFIX),
                data = {},
            ),
            dcc.Store(
                id=self._get_store_id(self.VIEWER_LAYOUT_CONFIG_STORE_SUFFIX), data={}
            ),
            dcc.Store(
                id=self._get_store_id(self.VIEWER_COLOR_SCALE_STORE_SUFFIX),
                data=self.color_scheme,
            ),
        ]

        main_layout = dbc.Container(
            fluid=True,
            children=[
                html.Div(
                    id=self._get_id(self._MAIN_STATUS_ALERT_ID_SUFFIX), className="mb-2"
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                left_panel_controls,
                                bottom_left_row,
                                notes_row,
                                shutdown_button,
                            ],
                            width=12,
                            lg=4,
                            className="mb-3 mb-lg-0",
                            style={
                                "maxHeight": "calc(100vh - 70px)",
                                "overflowY": "auto",
                            },
                        ),
                        dbc.Col(
                            right_panel_viewer,
                            width=12,
                            lg=8,
                            style={
                                "maxHeight": "calc(100vh - 70px)",
                                "overflowY": "hidden",  # Graph usually handles its own scroll
                            },
                        ),
                    ],
                    className="g-3",  # Gutters
                ),
                dcc.Interval(
                    id=self._get_id(self._DATA_POLLING_INTERVAL_ID_SUFFIX),
                    interval=self.data_polling_interval_ms,
                    n_intervals=0,
                    disabled=False,  # Initially disabled, enabled by acquirer status
                ),
                *shared_stores_for_layout,
                dcc.Store(
                id=self._get_store_id("auto-poll-config-store"),
                data={"poll_ms": self.data_polling_interval_ms},
                ),
            ],
            style={"paddingTop": "10px"},
        )
        return main_layout

    def register_callbacks(self, app: Dash, **kwargs: Any) -> None:
        """Registers all necessary Dash callbacks for this component."""
        logger.info(
            f"Registering callbacks for VideoModeComponent '{self.component_id}'"
        )

        # Orchestrator stores that tab controllers might need to read from or influence
        orchestrator_stores_for_tabs: Dict[str, Any] = {
            VideoModeComponent.LATEST_PROCESSED_DATA_STORE_SUFFIX: self._get_store_id(
                self.LATEST_PROCESSED_DATA_STORE_SUFFIX
            ),
            VideoModeComponent._MAIN_STATUS_ALERT_ID_SUFFIX: self._get_id(
                self._MAIN_STATUS_ALERT_ID_SUFFIX
            ),
            VideoModeComponent._TABS_ID_SUFFIX: self._get_id(self._TABS_ID_SUFFIX),
            VideoModeComponent.VIEWER_DATA_STORE_SUFFIX: self._get_store_id(
                self.VIEWER_DATA_STORE_SUFFIX
            ),
            VideoModeComponent.VIEWER_UI_STATE_STORE_SUFFIX: self._get_store_id(
                self.VIEWER_UI_STATE_STORE_SUFFIX,
            ),
        }
        # Shared viewer stores that tab controllers will write to
        shared_viewer_store_ids_for_tabs = {
            "viewer_data_store": self._get_store_id(self.VIEWER_DATA_STORE_SUFFIX),
            "viewer_ui_state_store": self._get_store_id(self.VIEWER_UI_STATE_STORE_SUFFIX),
            "layout_config_store": self._get_store_id(
                self.VIEWER_LAYOUT_CONFIG_STORE_SUFFIX
            ),
            "color_scale_store": self._get_store_id(
                self.VIEWER_COLOR_SCALE_STORE_SUFFIX
            ),
        }

        self.shared_viewer.register_callbacks(
            app,
            viewer_data_store_id=shared_viewer_store_ids_for_tabs["viewer_data_store"],
            viewer_ui_state_store_id=shared_viewer_store_ids_for_tabs["viewer_ui_state_store"],
            layout_config_store_id=shared_viewer_store_ids_for_tabs[
                "layout_config_store"
            ],
            color_scale_store_id=shared_viewer_store_ids_for_tabs[
                "color_scale_store"
            ],
        )

        shared_viewer_graph_actual_id = self.shared_viewer.get_graph_id()

        for tc in self.tab_controllers:
            callback_kwargs_for_tab = {
                "orchestrator_stores": orchestrator_stores_for_tabs,
                "shared_viewer_store_ids": shared_viewer_store_ids_for_tabs,
            }
            if isinstance(tc, (AnnotationTabController, LiveViewTabController)):
                callback_kwargs_for_tab["shared_viewer_graph_id"] = (
                    shared_viewer_graph_actual_id
                )

            tc.register_callbacks(app, **callback_kwargs_for_tab)  # type: ignore

        self._register_data_polling_interval_callback(app)
        self._register_tab_switching_callback(app)
        self._register_quam_save_button_callback(app)

        @app.callback(
            Output(self._get_id("shutdown-output"), "children"),
            Input(self._get_id("shutdown-button"), "n_clicks"),
            prevent_initial_call=True,
        )
        def shutdown_button_cb(n_clicks):
            if not n_clicks:
                raise PreventUpdate
            
            logger.info("Shutdown button clicked")
            threading.Thread(target=self.shutdown, daemon=True).start()
            return "Shutting down video mode..."
        @app.callback(
            Output(self._get_id(self._DATA_POLLING_INTERVAL_ID_SUFFIX), "interval"),
            Input(self._get_store_id("auto-poll-config-store"), "data"),
            prevent_initial_call=False,
        )
        def _apply_auto_poll_config(cfg):
            try:
                poll_ms = int((cfg or {}).get("poll_ms", self.data_polling_interval_ms))
                # clamp to something sane
                poll_ms = max(50, min(poll_ms, 5000))
                return poll_ms
            except Exception:
                return self.data_polling_interval_ms


        # Register save button callback
        @app.callback(
            Output(
                self._get_id(self._MAIN_STATUS_ALERT_ID_SUFFIX),
                "children",
                allow_duplicate=True,
            ),
            Input(self._get_id("save-button"), "n_clicks"),
            State(self._get_store_id(self.VIEWER_DATA_STORE_SUFFIX), "data"),
            State(self._get_id("save-notes-textarea"), "value"),
            prevent_initial_call=True,
        )
        def handle_save_button(
            n_clicks, current_viewer_data_ref: Optional[Dict[str, str]], notes_text
        ):
            if not n_clicks:
                raise PreventUpdate

            if current_viewer_data_ref and "key" in current_viewer_data_ref:
                results_key = current_viewer_data_ref["key"]
            else:
                results_key = data_registry.LIVE_DATA_KEY

            try:
                details = self.save(results_key=results_key)
                import os
                save_dir = details["path"]
                if not os.path.isdir(save_dir):
                    save_dir = os.path.dirname(save_dir)
                self.data_acquirer.machine.save(save_dir)
                notes = (notes_text or "").strip()
                if notes: 
                    try:
                        notes_path = os.path.join(save_dir, "notes.txt")
                        with open(notes_path, "w", encoding="utf-8") as f:
                            f.write(notes)
                    except Exception as e_notes: 
                        logger.error(f"(Notes save failed: {e_notes})")
            except Exception as e:
                message = (
                    f"Error saving data, please configure the data_root_folder. "
                    "To change the data_root_folder, please run "
                    "**qualibrate-config config --storage-location "
                    "<your-desired-root-folder>}**"
                )
                logger.error(f"{message}: \n{e}")
                return dbc.Alert(
                    dcc.Markdown(message),
                    color="danger",
                    dismissable=True,
                )

            message = f"Data **#{details['idx']}** saved to {details['path']}."
            if ".qualibrate" in str(details["path"]):
                message += "To change the data root folder, please run "
                "**qualibrate-config config --storage-location "
                "<your-desired-root-folder>}**"

            return dbc.Alert(
                dcc.Markdown(message),
                color="success",
                dismissable=True,
                # No duration: stays until dismissed or replaced
            )
    def _register_quam_save_button_callback(self, app: Dash) -> None:
        @app.callback(
            Output(self._get_id(self._MAIN_STATUS_ALERT_ID_SUFFIX), "children", allow_duplicate=True),
            Input(self._get_id("save-quam-button"), "n_clicks"),
            State(self._get_id("save-notes-textarea"), "value"),
            prevent_initial_call=True,
        )
        def handle_save_quam_button(n_clicks, notes_text):
            if not n_clicks:
                raise PreventUpdate
            try:
                self.data_acquirer.machine.save(self.save_path) 
                import os
                notes = (notes_text or "").strip()
                if notes: 
                    try:
                        notes_path = os.path.join(self.save_path, "notes.txt")
                        with open(notes_path, "w", encoding="utf-8") as f:
                            f.write(notes)
                    except Exception as e_notes: 
                        logger.error(f"(Notes save failed: {e_notes})")
                message = "QUAM state successfully saved."
                color = "success"
                print(message)
            except Exception as e:
                message = f"Failed to save QUAM state: {e}"
                color = "danger"
                print(message)
            return dbc.Alert(
                message,
                color=color,
                dismissable=True,
            )
        @app.callback(
            Output(self._get_id(self._MAIN_STATUS_ALERT_ID_SUFFIX), "children", allow_duplicate = True), 
            Input(self._get_id("save-quam-path"), "value"), 
            prevent_initial_call = True
        )
        def set_quam_state_path(input_path):
            if not input_path:
                raise PreventUpdate
            self.save_path = input_path
            return dbc.Alert(
                f"Save Path Updated to {input_path}", 
                color = "info", 
                dismissable = True, 
                duration = 2000
            )
        
    def _register_data_polling_interval_callback(self, app: Dash) -> None:
        """Registers callback for periodically polling the data acquirer."""

        graph_id = self.shared_viewer.get_graph_id()

        @app.callback(
            Output(self._get_store_id(self.LATEST_PROCESSED_DATA_STORE_SUFFIX), "data"),
            Output(
                self._get_store_id(self.VIEWER_DATA_STORE_SUFFIX),
                "data",
                allow_duplicate=True,
            ),
            Output(
                self._get_id(self._MAIN_STATUS_ALERT_ID_SUFFIX),
                "children",
                allow_duplicate=True,
            ),
            Output(self._get_store_id("auto-poll-config-store"), "data"),
            Output(graph_id, "figure", allow_duplicate=True),
            Input(self._get_id(self._DATA_POLLING_INTERVAL_ID_SUFFIX), "n_intervals"),
            State(self._get_store_id(self.VIEWER_DATA_STORE_SUFFIX), "data"),
            State(self._get_id(self._TABS_ID_SUFFIX), "value"),
            State(self._get_store_id("auto-poll-config-store"), "data"),
            prevent_initial_call=True,
        )
        def handle_data_polling(
            _n_intervals: int,
            current_viewer_data_ref: Optional[Dict[str, str]],
            active_tab_value: Optional[str],
            current_poll_config: Optional[Dict],
        ) -> Tuple[Any, Any, Any, Any, Any]:
            if not ctx.triggered_id:
                raise PreventUpdate

            acquirer_response = self.data_acquirer.get_latest_data()
            data_object = acquirer_response.get("data")
            error = acquirer_response.get("error")
            status = acquirer_response.get("status", "unknown")
            self._last_known_acquirer_status = status
            seq = acquirer_response.get("seq", None)
            auto_poll_store_update: Any = no_update

            alert_children: Any = no_update
            latest_processed_data_ref_for_store: Any = no_update
            viewer_primary_data_ref_update: Any = no_update
            figure_update: Any = no_update

            if error:
                logger.error(f"Acquisition error from acquirer: {error}")
                alert_children = dbc.Alert(
                    f"Acquisition Error: {str(error)[:200]}",
                    color="danger",
                    dismissable=True,
                )
            elif status == "error" and not error:
                alert_children = dbc.Alert(
                    "Acquisition system in error state.",
                    color="warning",
                    dismissable=True,
                )

            if data_object is not None and status == "running":
                if seq is None or self._last_pushed_seq != seq: 
                    self._last_pushed_seq = seq

                    current_poll_ms = (current_poll_config or {}).get("poll_ms", self.data_polling_interval_ms)
                    if current_poll_ms != 150:
                        auto_poll_store_update = {"poll_ms": 150}

                    live_data_object = {
                        "base_image_data": data_object,
                        "annotations": {"points": [], "lines": []},
                    }
                    new_version = data_registry.set_data(
                        data_registry.LIVE_DATA_KEY, live_data_object,
                    )
                    self._current_live_data_version = new_version

                    data_reference = {
                        "key": data_registry.LIVE_DATA_KEY,
                        "version": new_version,
                    }
                    latest_processed_data_ref_for_store = data_reference

                    is_live_tab = any(
                        isinstance(tc, (LiveViewTabController, VoltageControlTabController))
                        and tc.get_tab_value() == active_tab_value
                        for tc in self.tab_controllers
                    )
                    if is_live_tab:
                        viewer_primary_data_ref_update = data_reference
                        figure_update = self.shared_viewer._create_figure_from_live_data(
                            live_data_object
                        )
                        if self.shared_viewer._last_layout_shapes:
                            figure_update.update_layout(
                                shapes=self.shared_viewer._last_layout_shapes
                            )
            else: 
                    current_poll_ms = (current_poll_config or {}).get("poll_ms", self.data_polling_interval_ms)
                    downtime_ms = min(current_poll_ms*2, 2000)
                    auto_poll_store_update = {"poll_ms": downtime_ms}
                    
            return (
                latest_processed_data_ref_for_store,
                viewer_primary_data_ref_update,
                alert_children,
                auto_poll_store_update,
                figure_update,
            )

    def _register_tab_switching_callback(self, app: Dash) -> None:
        """Registers callback for handling tab activation and deactivation."""
        outputs = [
            Output(
                self._get_store_id(self.VIEWER_DATA_STORE_SUFFIX),
                "data",
                allow_duplicate=True,
            ),
            Output(
                self._get_store_id(self.VIEWER_UI_STATE_STORE_SUFFIX),
                "data",
                allow_duplicate=True,
            ),            
            Output(
                self._get_store_id(self.VIEWER_LAYOUT_CONFIG_STORE_SUFFIX),
                "data",
                allow_duplicate=True,
            ),
            Output(self._get_id(self._MAIN_STATUS_ALERT_ID_SUFFIX), "children", allow_duplicate=True),
        ]
        inputs = [Input(self._get_id(self._TABS_ID_SUFFIX), "value")]

        @app.callback(outputs, inputs, prevent_initial_call=True)
        def handle_tab_switch(new_active_tab_value: str) -> Tuple[Any, Any]:
            if not self.tab_controllers or not new_active_tab_value:
                logger.warning("Tab switch triggered with no tabs or no new value.")
                return no_update, no_update, no_update, no_update

            # Only call deactivate if the tab actually changed from a known previous one
            if ctx.triggered_id and self._active_tab_value != new_active_tab_value:
                prev_tc = next(
                    (
                        tc
                        for tc in self.tab_controllers
                        if tc.get_tab_value() == self._active_tab_value
                    ),
                    None,
                )
                if prev_tc:
                    prev_tc.on_tab_deactivated()

            active_tc = next(
                (
                    tc
                    for tc in self.tab_controllers
                    if tc.get_tab_value() == new_active_tab_value
                ),
                None,
            )
            if not active_tc:
                logger.warning(
                    f"No tab controller found for tab value: {new_active_tab_value}"
                )
                return no_update, no_update, no_update

            for tc in self.tab_controllers:
                tc.is_active = (tc is active_tc)

            store_updates_from_tab = active_tc.on_tab_activated()
            self._active_tab_value = new_active_tab_value  # Update active tab

            viewer_data_update = store_updates_from_tab.get(
                self.VIEWER_DATA_STORE_SUFFIX, no_update
            )
            viewer_ui_state_update = store_updates_from_tab.get(
                self.VIEWER_UI_STATE_STORE_SUFFIX, no_update
            )            
            layout_config_update = store_updates_from_tab.get(
                self.VIEWER_LAYOUT_CONFIG_STORE_SUFFIX, no_update
            )
            main_status_update = store_updates_from_tab.get(self._MAIN_STATUS_ALERT_ID_SUFFIX, no_update)

            # If the new mode is 'live' (from tab activation), ensure primary_update
            # points to the latest known live data version.
            if (
                isinstance(viewer_data_update, dict)
                and viewer_data_update.get("key") == data_registry.LIVE_DATA_KEY
            ):
                if self._current_live_data_version:  # A version from polling exists
                    viewer_data_update = {
                        "key": data_registry.LIVE_DATA_KEY,
                        "version": self._current_live_data_version,
                    }

            return viewer_data_update, viewer_ui_state_update, layout_config_update, main_status_update

    def shutdown(self) -> None:
        """
        Stops acquisition, closes DAC and other external connections, then calls shutdown_callback.

        Each step is attempted even if an earlier one fails.
        """
        time.sleep(0.3)

        def attempt(description: str, fn: Callable[[], Any]) -> None:
            try:
                fn()
                logger.info(f"Shutdown: {description} done")
            except Exception as e:
                logger.error(f"Shutdown: {description} failed: {e}", exc_info=True)

        if hasattr(self.data_acquirer, "shutdown"):
            attempt("data acquirer shutdown", self.data_acquirer.shutdown)
        else:
            attempt("stop acquisition", self.data_acquirer.stop_acquisition)

        machine = getattr(self.data_acquirer, "machine", None)
        disconnect = getattr(machine, "disconnect_from_external_source", None)
        if callable(disconnect):
            attempt("DAC disconnect", disconnect)

        for close_fn in self.close_on_shutdown:
            attempt(f"close {getattr(close_fn, '__qualname__', repr(close_fn))}", close_fn)

        if self.shutdown_callback:
            attempt("shutdown callback", self.shutdown_callback)

    def save(self, results_key: str) -> Dict[str, Any]:
        image_data = data_registry.get_data(results_key)

        if image_data is None:
            logger.error(
                f"Error saving results: {results_key} not found in data registry."
            )
            live_data = data_registry.get_data(data_registry.LIVE_DATA_KEY)
            static_data = data_registry.get_data(data_registry.STATIC_DATA_KEY)
            if isinstance(live_data, dict):
                image_data = live_data
            elif isinstance(static_data, dict):
                image_data = static_data
            else:
                raise ValueError(
                    "No data found in data registry for saving. "
                    "Please provide data to save."
                )
        results = {"image_data": image_data}

        voltage_control = getattr(self.data_acquirer, "voltage_control_component", None)
        if voltage_control is not None:
            results["dac_history"] = voltage_control.get_history()

        # Add plotly graphs from the shared viewer
        try:
            # Temporary import check since qualang tools does not yet support plotly
            from qualang_tools.results.data_handler.data_processors import (
                plotly_graph_saver,
            )

            results["figures"] = self.shared_viewer.get_figures()
        except ImportError:
            pass
        return save_data(results)
