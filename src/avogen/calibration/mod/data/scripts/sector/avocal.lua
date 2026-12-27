package.path = package.path .. ";data/scripts/lib/?.lua;data/scripts/?.lua"

-- namespace AvoCalSector
AvoCalSector = {}

local records = include("avocal/records")

-- ships stand in a cube grid around the centre: close enough that the game does not remove
-- them as out of bounds, far enough apart that even large ships never touch
local spacing, side = 1000, 7

local function gridPosition(index)
    local function axis(step) return (math.floor(index / step) % side - math.floor(side / 2)) * spacing end
    return vec3(axis(1), axis(side), axis(side * side))
end

-- updates between creating the ships and reading them; the sector updates about twice a second
local settleUpdates = 3

local ships = {}
local updates = 0

local function create()
    local faction = Galaxy():createFaction("AvoCal", Sector():getCoordinates())
    for i, entry in ipairs(include("avocal_input").ships) do
        records.try(entry.id, function()
            local position = Matrix()
            position.translation = gridPosition(i - 1)
            local ship = Sector():createShip(faction, "", LoadPlanFromString(entry.xml), position)
            ship.invincible = true
            -- without a crew the ship only reaches a fraction of its speed
            ship.crew = ship.idealCrew
            ships[#ships + 1] = {id = entry.id, entity = ship}
        end)
    end
end

-- A value that cannot be read stays out of the record, Python stores it as null.
local readers = {
    sockets = function(id) return ReadOnlyShipSystem(id).numSockets end,
    max_velocity = function(id) return Engine(id).maxVelocity end,
    acceleration = function(id) return Engine(id).acceleration end,
    yaw = function(id) return Thrusters(id).currentYaw end,
    pitch = function(id) return Thrusters(id).currentPitch end,
    roll = function(id) return Thrusters(id).currentRoll end,
}

local function measure()
    for _, ship in ipairs(ships) do
        records.try(ship.id, function()
            if not valid(ship.entity) then error("ship was removed before it could be read") end
            local fields = {id = ship.id}
            for name, read in pairs(readers) do
                local readable, value = pcall(read, ship.entity.id)
                if readable then fields[name] = value end
            end
            records.emit("ship", fields)
        end)
    end
end

function AvoCalSector.getUpdateInterval()
    return 0
end

function AvoCalSector.update()
    updates = updates + 1
    local ok, message = pcall(function()
        if updates == 1 then create() end
        if updates == 1 + settleUpdates then measure() end
    end)
    if not ok then records.emit("error", {id = "ships", message = tostring(message)}) end
    if updates == 1 + settleUpdates or not ok then
        records.emit("done")
        Server():stop()
    end
end
