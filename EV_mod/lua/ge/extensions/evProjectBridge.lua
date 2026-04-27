-- evProjectBridge.lua
-- GE Lua extension that acts as a communication bridge between BeamNGpy (Python) and the UI app.
-- Place this file at: lua/ge/extensions/evProjectBridge.lua
--
-- Usage from Python (BeamNGpy):
--   Send string to UI:   bng.control.queue_lua_command('extensions.evProjectBridge.sendToUI("hello from python")')
--   Read string from UI: bng.control.queue_lua_command('extensions.evProjectBridge.readFromUI()', response=True)

local M = {}

-- Storage for messages
local lastMessageFromUI = ""
local lastMessageFromPython = ""

-- Dedicated battery-widget channel (isolated from EV game UI channel)
local lastBatteryMessageFromUI = ""
local lastBatteryMessageFromPython = ""

-- Flowgraph reply channel (separate from UI messages)
local flowgraphReplyQueue = {}
local messageSent = false  -- armed by Node 1; kept for compatibility/logical state

local function _decodeJsonMaybe(value)
  if type(value) ~= 'string' or value == '' then
    return nil
  end
  local ok, decoded = pcall(function()
    if jsonDecode then return jsonDecode(value) end
    if json and json.decode then return json.decode(value) end
    return nil
  end)
  if ok and type(decoded) == 'table' then
    return decoded
  end
  return nil
end

local function _isOutOfFuelMessage(msg)
  local obj = msg
  if type(msg) == 'string' then
    obj = _decodeJsonMaybe(msg)
  end
  if type(obj) ~= 'table' then
    return false
  end
  return tostring(obj.route or '') == 'Python' and tostring(obj.Message or '') == 'OutOfFuel'
end

--- Called by Python (via queue_lua_command) to send a string to the UI app.
--- The UI app receives it via the 'evProjectMessage' guihook event.
--- This is the ORIGINAL function used by the UI layer — does NOT affect flowgraph.
--- @param msg string The message string to send to the UI.
M.sendToUI = function(msg)
  lastMessageFromPython = msg or ""
  guihooks.trigger('evProjectMessage', { message = lastMessageFromPython })
  log('I', 'evProjectBridge', 'Sent to UI: ' .. tostring(lastMessageFromPython))
end

--- Called by Python to send a battery-specific message to the battery widget UI.
--- Uses a dedicated guihook event and dedicated storage to avoid interference.
--- @param msg string The message string to send to the battery UI.
M.sendBatteryToUI = function(msg)
  lastBatteryMessageFromPython = msg or ""
  guihooks.trigger('evBatteryMessage', { message = lastBatteryMessageFromPython })
  log('I', 'evProjectBridge', 'Sent to Battery UI: ' .. tostring(lastBatteryMessageFromPython))
end

--- Called by Python (via queue_lua_command) to reply to a flowgraph wait node.
--- Sets the replyAvailable flag so the "Wait for Python Reply" node can detect it.
--- Does NOT trigger any UI guihook — it is purely for flowgraph consumption.
--- Only effective if messageSent is true (armed by sendAndWaitForReply).
--- @param msg string The reply message from Python.
M.sendToFlowgraph = function(msg)
  local queuedMsg = msg or ""
  if _isOutOfFuelMessage(queuedMsg) then
    table.insert(flowgraphReplyQueue, 1, queuedMsg)
    log('I', 'evProjectBridge', 'Flowgraph PRIORITY reply queued (OutOfFuel): ' .. tostring(queuedMsg))
  else
    table.insert(flowgraphReplyQueue, queuedMsg)
    log('I', 'evProjectBridge', 'Flowgraph reply queued: ' .. tostring(queuedMsg))
  end
end

--- Called by flowgraph Node 1 to send a message to Python AND arm the wait.
--- Stores the message for Python to poll via readFromUI(), clears any stale
--- reply, and sets messageSent=true so the wait node starts listening.
--- @param msg string The message to send to Python.
M.sendAndWaitForReply = function(msg)
  lastMessageFromUI = msg or ""
  flowgraphReplyQueue = {}
  messageSent = true
  log('I', 'evProjectBridge', 'Flowgraph message sent, waiting for reply: ' .. tostring(msg))
end

--- Called by the UI app (via bngApi.engineLua) to send a string back to Python.
--- Python reads it with readFromUI().
--- @param msg string The message string from the UI.
M.receiveFromUI = function(msg)
  lastMessageFromUI = msg or ""
  log('I', 'evProjectBridge', 'Received from UI: ' .. tostring(lastMessageFromUI))
end

--- Called by battery UI app to send data back to Python on dedicated channel.
--- @param msg string The message string from battery UI.
M.receiveFromBatteryUI = function(msg)
  lastBatteryMessageFromUI = msg or ""
  log('I', 'evProjectBridge', 'Received from Battery UI: ' .. tostring(lastBatteryMessageFromUI))
end

--- Called by Python (via queue_lua_command with response=True) to read the last message from the UI.
--- Returns a plain string because the tech protocol applies tostring() to the return value.
--- @return string The last message string from the UI.
M.readFromUI = function()
  return lastMessageFromUI
end

--- Called by Python to read the last message sent from battery UI.
--- @return string The last battery UI message string.
M.readFromBatteryUI = function()
  return lastBatteryMessageFromUI
end

--- Called by Python to read the last message that was sent to the UI (echo/debug).
--- @return string The last message sent to the UI.
M.readLastSent = function()
  return lastMessageFromPython
end

--- Called by Python to read the last message sent to battery UI.
--- @return string The last message sent to battery UI.
M.readLastBatterySent = function()
  return lastBatteryMessageFromPython
end

--- Check if a reply from Python is available (for flowgraph polling).
--- Returns true ONLY if messageSent is true AND replyAvailable is true.
--- This prevents stale replies from firing the wait node.
--- @return bool true if a new reply is waiting.
M.hasReply = function()
  return #flowgraphReplyQueue > 0
end

--- Read the flowgraph reply from Python and clear all flags so it only fires once.
--- @return string The reply message from Python.
M.readReply = function()
  if #flowgraphReplyQueue == 0 then
    messageSent = false
    return ""
  end

  local reply = table.remove(flowgraphReplyQueue, 1)
  if #flowgraphReplyQueue == 0 then
    messageSent = false
  end
  return reply
end

--- Clear all flowgraph state. Called at project start or to reset.
M.clearReply = function()
  flowgraphReplyQueue = {}
  messageSent = false
end

-- ======================== Minimap Markers ========================
-- Stores positions and draws them on the minimap via the onDrawOnMinimap hook.
-- Also creates 3D race_marker objects for in-world visibility.
local activeMarkers = {}
local raceMarkerModule = require("scenario/race_marker")

--- Add or update a marker visible on the minimap and in the 3D world.
--- @param id string   Unique marker ID
--- @param x number    World X position
--- @param y number    World Y position
--- @param z number    World Z position
--- @param radius number (optional) Marker radius, default 3
M.addMapMarker = function(id, x, y, z, radius)
  if not id or not x or not y or not z then
    log('E', 'evProjectBridge', 'addMapMarker: id, x, y, z are required')
    return
  end
  -- Remove existing marker with same id
  M.removeMapMarker(id)
  radius = radius or 3
  local pos = vec3(x, y, z)
  local entry = { pos = pos, radius = radius, marker3d = nil }
  -- Create 3D marker for in-world visibility
  local ok, marker3d = pcall(function()
    local m = raceMarkerModule.createRaceMarker(true, 'overhead')
    m:setToCheckpoint({pos = pos, radius = radius})
    m:setMode('default')
    return m
  end)
  if ok and marker3d then
    entry.marker3d = marker3d
  end
  activeMarkers[id] = entry
  log('I', 'evProjectBridge', 'Map marker added: ' .. tostring(id))
end

--- Remove a marker by ID.
--- @param id string The marker ID to remove
M.removeMapMarker = function(id)
  local entry = activeMarkers[id]
  if entry then
    if entry.marker3d then
      pcall(function() entry.marker3d:clearMarkers() end)
    end
    activeMarkers[id] = nil
    log('I', 'evProjectBridge', 'Map marker removed: ' .. tostring(id))
  end
end

--- Remove all markers.
M.clearAllMapMarkers = function()
  for id, entry in pairs(activeMarkers) do
    if entry.marker3d then
      pcall(function() entry.marker3d:clearMarkers() end)
    end
  end
  activeMarkers = {}
  log('I', 'evProjectBridge', 'All map markers cleared')
end

--- Called by the minimap system every frame to draw custom markers.
M.onDrawOnMinimap = function(td)
  local camPos = core_camera.getPosition()
  for _, entry in pairs(activeMarkers) do
    if entry.pos:distance(camPos) < 1000 then
      ui_apps_minimap_utils.simpleCircleWithEdgePointer(entry.pos)
    end
  end
end

--- Hook: called when the extension is loaded
M.onExtensionLoaded = function()
  log('I', 'evProjectBridge', 'EV Project Bridge extension loaded.')
end

return M
