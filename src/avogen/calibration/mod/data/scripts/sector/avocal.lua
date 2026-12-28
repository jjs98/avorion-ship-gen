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

local ships, scans = {}, {}
local updates = 0

local function create()
    local faction = Galaxy():createFaction("AvoCal", Sector():getCoordinates())
    local input = include("avocal_input")
    local cell = 0
    local function add(list, entry)
        local index = cell
        cell = cell + 1
        records.try(entry.id, function()
            local position = Matrix()
            position.translation = gridPosition(index)
            local ship = Sector():createShip(faction, "", LoadPlanFromString(entry.xml), position)
            ship.invincible = true
            -- without a crew the ship only reaches a fraction of its speed
            ship.crew = ship.idealCrew
            list[#list + 1] = {id = entry.id, entity = ship, details = entry.details, drained = entry.drained}
        end)
    end
    for _, entry in ipairs(input.ships or {}) do add(ships, entry) end
    for _, entry in ipairs(input.scans or {}) do add(scans, entry) end
end

-- distance from the origin of each ray to the point it hits, -1 if it hits nothing
local function scan(entity, rays)
    -- rays would stop at the shield of a shield generator
    entity.shieldDurability = 0
    local centre = entity.translationf
    local hits = {}
    for i, r in ipairs(rays) do
        local origin = vec3(centre.x + r[1], centre.y + r[2], centre.z + r[3])
        -- twice the distance to the centre: far enough to pass the whole block
        local length = 2 * math.sqrt(r[1] * r[1] + r[2] * r[2] + r[3] * r[3])
        local ray = Ray(origin, vec3(r[4] * length, r[5] * length, r[6] * length))
        ray.planeIntersectionThickness = 0
        local hit, point = Sector():intersectBeamRay(ray)
        hits[i] = -1
        if hit and point then
            local x, y, z = point.x - origin.x, point.y - origin.y, point.z - origin.z
            hits[i] = math.sqrt(x * x + y * y + z * z)
        end
    end
    return hits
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

-- the values the game shows in the ship overview, in the units of the game's UI
local craftNames = {
    "MaxVelocity", "MainThrust", "BrakeThrust", "YawSpeed", "PitchSpeed", "RollSpeed", "Mass",
    "SubsystemSockets", "ProcessingPower", "CargoHold", "CrewCapacities", "RequiredEnergy",
    "ProducedEnergy", "StorableEnergy", "HangarSpace", "TorpedoSpace", "ProductionCapacity",
    "CloningCapacity", "AcademyCapacity", "HyperspaceRange", "HyperspaceCooldown",
    "HyperspaceEnergy", "EngineersRequired", "RepairersRequired", "Shield",
}

local function crewByProfession(crew)
    local result = {}
    for name, profession in pairs({engineers = CrewProfessionType.Engine, mechanics = CrewProfessionType.Repair,
                                   gunners = CrewProfessionType.Gunner, miners = CrewProfessionType.Miner}) do
        result[name] = crew:getMembersByProfession(profession)
    end
    result.size = crew.size
    return result
end

local detailReaders = {
    crew_min = function(e) return crewByProfession(e.minCrew) end,
    crew_ideal = function(e) return crewByProfession(e.idealCrew) end,
    quarters = function(e) return e.maxCrewSize end,
    crew = function(e) return crewByProfession(e.crew) end,
    craft = function(e)
        local overview = CraftStatsOverview(e)
        overview:update(e)
        local result = {}
        for _, name in ipairs(craftNames) do
            result[name] = overview:getValue(CraftStatsOverviewStat[name])
        end
        return result
    end,
    protected = function(e) return {StructuralIntegrity(e.id):getProtectedBlocks()} end,
    shafts = function(e)
        local launcher = TorpedoLauncher(e.id)
        local result = {}
        for i, shaft in ipairs({launcher:getShafts()}) do result[i] = launcher:getMaxTorpedoes(shaft) end
        return result
    end,
    hangar_start = function(e)
        local position = Hangar(e.id):getRandomStartPosition().translation
        local centre = e.translationf
        return {position.x - centre.x, position.y - centre.y, position.z - centre.z}
    end,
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
            if ship.details then
                for name, read in pairs(detailReaders) do
                    local readable, value = pcall(read, ship.entity)
                    if readable then fields[name] = value end
                end
            end
            records.emit("ship", fields)
        end)
    end
    local rays = include("avocal_input").rays
    for _, ship in ipairs(scans) do
        records.try(ship.id, function()
            if not valid(ship.entity) then error("ship was removed before it could be read") end
            records.emit("scan", {id = ship.id, hits = scan(ship.entity, rays)})
        end)
    end
end

-- A ship marked "drained" gets an empty energy storage, an order to fly and boost, and is read
-- again some updates later: only then does a lack of energy show.
local drainedUpdates = 24

local currentReaders = {
    thruster_yaw = function(e) return Thrusters(e.id).currentYaw end,
    engine_acceleration = function(e) return Engine(e.id).acceleration end,
    engine_boost = function(e) return Engine(e.id).boost end,
    energy_stored = function(e) return EnergySystem(e.id).energy end,
    energy_required_now = function(e) return EnergySystem(e.id).requiredEnergy end,
}

local function drain()
    local found = false
    for _, ship in ipairs(ships) do
        if ship.drained then
            records.try(ship.id, function()
                local e = ship.entity
                EnergySystem(e.id).energy = 0
                local ahead = e.translationf + vec3(0, 0, 100000)
                ShipAI(e.id):setFly(ahead, 0)
                found = true
            end)
        end
    end
    return found
end

local function boost()
    for _, ship in ipairs(ships) do
        if ship.drained then pcall(function() Engine(ship.entity.id).boost = true end) end
    end
end

local function readDrained()
    for _, ship in ipairs(ships) do
        if ship.drained then
            records.try(ship.id, function()
                if not valid(ship.entity) then error("ship was removed before it could be read") end
                local fields = {id = ship.id}
                for name, read in pairs(currentReaders) do
                    local readable, value = pcall(read, ship.entity)
                    if readable then fields[name] = value end
                end
                for _, name in ipairs({"craft", "protected"}) do
                    local readable, value = pcall(detailReaders[name], ship.entity)
                    if readable then fields[name] = value end
                end
                records.emit("drained", fields)
            end)
        end
    end
end

local waiting = false

function AvoCalSector.getUpdateInterval()
    return 0
end

function AvoCalSector.update()
    updates = updates + 1
    local finished = false
    local ok, message = pcall(function()
        local read = 1 + settleUpdates
        if updates == 1 then create() end
        if updates == read then
            measure()
            waiting = drain()
            finished = not waiting
        elseif updates > read then
            boost()
            if updates == read + drainedUpdates then
                readDrained()
                finished = true
            end
        end
    end)
    if not ok then records.emit("error", {id = "ships", message = tostring(message)}) end
    if finished or not ok then
        records.emit("done")
        Server():stop()
    end
end
