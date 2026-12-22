# Charger Maintenance Runbook (synthetic)

## Charger offline
If a charger reports offline for more than 10 minutes: 1) check the network status of the site gateway, 2) trigger a remote reboot from the operations console, 3) if it is still offline after 2 reboots, create a P2 field ticket. Field technicians must reach the site within 4 hours in city zones and 8 hours in outer zones (Yelahanka, Electronic City).

## Connector fault
Mark the connector as unavailable in the app immediately so customers are not routed to it. Create a P3 ticket and attach the fault code.

## Preventive maintenance
Every charger receives preventive maintenance every 90 days: cable inspection, connector cleaning, firmware update and an insulation test.

## Data quality issues
Sessions with negative energy, end time before start time, or unknown station IDs are held in the quarantine table and reviewed by the data team every morning.
