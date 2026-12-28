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
            list[#list + 1] = {id = entry.id, entity = ship, details = entry.details, drained = entry.drained, inspect = entry.inspect, stores = entry.stores}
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

-- A ship marked "inspect" reports the blocks the game made of its plan, then flies for a while
-- and reports what is left of it.
local chunk = 100
local waiting = false

local function colour(value)
    local function byte(part) return math.floor(part * 255 + 0.5) end
    return string.format("%02x%02x%02x%02x", byte(value.a), byte(value.r), byte(value.g), byte(value.b))
end

-- the code 0..5 of a direction: -x, +x, -y, +y, -z, +z
local function code(direction)
    for axis, value in ipairs({direction.x, direction.y, direction.z}) do
        if value > 0.5 then return axis * 2 - 1 end
        if value < -0.5 then return axis * 2 - 2 end
    end
end

local function blockRow(plan, index)
    local block = plan:getBlock(index)
    local box, orientation = block.box, block.orientation
    local readable, secondary = pcall(function() return colour(block.secondaryColor) end)
    local parent = block.parent
    if parent == nil or parent < 0 or parent > 2000000000 then parent = -1 end
    return {index, parent, block.blockIndex, block.material.value, colour(block.color),
            readable and secondary or "", box.lower.x, box.lower.y, box.lower.z,
            box.upper.x, box.upper.y, box.upper.z, code(orientation.look), code(orientation.up)}
end

local function triple(v) return {v.x, v.y, v.z} end

local function frame(m) return {right = triple(m.right), up = triple(m.up), look = triple(m.look)} end

local function inspect()
    local first = true
    for _, ship in ipairs(ships) do
        if ship.inspect then
            records.try(ship.id, function()
                local e = ship.entity
                if first then
                    first = false
                    records.emit("frames", {
                        identity = frame(Matrix()),
                        entity = {right = triple(e.right), up = triple(e.up), look = triple(e.look)},
                        look_up = frame(MatrixLookUp(vec3(0, 0, 1), vec3(0, 1, 0))),
                    })
                end
                local plan = Plan(e.id):get()
                local rows = {}
                for _, index in ipairs({plan:getBlockIndices()}) do
                    rows[#rows + 1] = blockRow(plan, index)
                    if #rows == chunk then
                        records.emit("blocks", {id = ship.id, blocks = rows})
                        rows = {}
                    end
                end
                if #rows > 0 then records.emit("blocks", {id = ship.id, blocks = rows}) end

                -- reassignParents builds the tree anew from the blocks that touch
                local copy = Plan(e.id):get()
                local before = copy.numBlocks
                copy:reassignParents(ship.id)
                local orphans, changed = 0, 0
                for _, index in ipairs({copy:getBlockIndices()}) do
                    if index ~= copy.rootIndex then
                        local block, old = copy:getBlock(index), plan:getBlock(index)
                        local parent = block.parent
                        if parent == nil or not copy:exists(parent) then
                            orphans = orphans + 1
                        elseif parent ~= old.parent then
                            changed = changed + 1
                        end
                    end
                end
                records.emit("reassigned", {id = ship.id, before = before, after = copy.numBlocks,
                                            orphans = orphans, changed = changed})

                -- start positions in the coordinates of the plan, the ship may be turned
                local starts = {}
                local inverse = e.position:getInverse()
                for _ = 1, 12 do
                    local readable, position = pcall(function()
                        return inverse:transformCoord(Hangar(e.id):getRandomStartPosition().translation)
                    end)
                    if readable then starts[#starts + 1] = triple(position) end
                end
                local readable, count = pcall(function() return TorpedoLauncher(e.id).numShafts end)
                local fields = {id = ship.id, hangar_starts = starts, num_shafts = readable and count or nil}
                records.emit("ship", fields)

                ShipAI(e.id):setFly(e.translationf + vec3(0, 0, 100000), 0)
                waiting = true
            end)
        end
    end
end

local function readFlown()
    local wreckage = #{Sector():getEntitiesByType(EntityType.Wreckage)}
    for _, ship in ipairs(ships) do
        if ship.inspect then
            records.try(ship.id, function()
                if not valid(ship.entity) then error("ship was removed before it could be read") end
                local e = ship.entity
                records.emit("flown", {id = ship.id, blocks = Plan(e.id).numBlocks, wreckage = wreckage,
                                       speed = length(Velocity(e.id).velocityf),
                                       moved = length(e.translationf - ship.start)})
            end)
        end
    end
end

-- A ship marked "stores": what fighters and torpedoes take of its hangar and torpedo storage
local function stores(ship)
    local TorpedoGenerator = include("torpedogenerator")
    local utility = include("torpedoutility")
    local e = ship.entity

    local fighter = FighterTemplate()
    local low, high = fighter.minFighterDiameter, fighter.maxFighterDiameter
    local fighters = {}
    for i, diameter in ipairs({low, 1, 1.5, 2, high}) do
        fighter.diameter = diameter
        fighters[i] = {diameter, fighter.volume}
    end

    local hangar = Hangar(e.id)
    fighter.diameter = 1.5
    local squad = hangar:addSquad("AvoCal")
    local used = {space = hangar.space, free_before = hangar.freeSpace, volume = fighter.volume}
    hangar:addFighter(squad, fighter)
    used.free_after = hangar.freeSpace

    local generator = TorpedoGenerator(1)
    local torpedoes, last = {}, nil
    for _, body in ipairs(utility.Bodies) do
        for _, warhead in ipairs(utility.Warheads) do
            last = generator:generate(0, 0, 0, Rarity(RarityType.Common), warhead.type, body.type)
            torpedoes[#torpedoes + 1] = {body.name, warhead.name, last.size}
        end
    end

    local launcher = TorpedoLauncher(e.id)
    local storage = {free_before = launcher.freeStorage, size = last.size}
    launcher:addTorpedo(last)
    storage.free_after = launcher.freeStorage

    records.emit("stores", {diameter_range = {low, high}, fighters = fighters, torpedoes = torpedoes,
                            hangar = used, storage = storage})
end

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
            for _, ship in ipairs(ships) do
                if ship.inspect and valid(ship.entity) then ship.start = ship.entity.translationf end
            end
            inspect()
            for _, ship in ipairs(ships) do
                if ship.stores then records.try(ship.id, stores, ship) end
            end
            finished = not waiting
        elseif updates > read then
            boost()
            if updates == read + drainedUpdates then
                readDrained()
                readFlown()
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
