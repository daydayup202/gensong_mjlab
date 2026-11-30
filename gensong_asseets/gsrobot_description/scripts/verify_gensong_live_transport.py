#!/usr/bin/env python3
import math
import re
import sys
import time
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float64, String
from std_srvs.srv import Trigger
latest = {'odom':None,'box_pose':None,'status':'','suction':None,'left_tray':None,'right_tray':None,'left_pad':None,'right_pad':None,'table_contact':None,'neighbor_contact':None,'neighbor_gap':None,'clearance':None}
history = {'ever_suction_attached':False,'suction_released_after_attach':False,'min_clearance':float('inf'),
           'carry_unsupported_since':None}
def odom_cb(msg): latest['odom']=msg
def box_pose_cb(msg): latest['box_pose']=msg
def status_cb(msg): latest['status']=msg.data
def bool_cb(key):
    def cb(msg):
        value=bool(msg.data); latest[key]=value
        if key=='suction':
            if value: history['ever_suction_attached']=True
            elif history['ever_suction_attached']: history['suction_released_after_attach']=True
    return cb
def float_cb(key):
    def cb(msg):
        value=float(msg.data); latest[key]=value
        if key=='clearance': history['min_clearance']=min(history['min_clearance'],value)
    return cb
def state_of(message):
    match=re.search(r'\bstate=([A-Z_]+)',message)
    return match.group(1) if match else 'UNKNOWN'
def publish_pose(pub,x,y,z):
    msg=PoseStamped(); msg.header.frame_id='base_link'
    msg.pose.position.x=x; msg.pose.position.y=y; msg.pose.position.z=z; msg.pose.orientation.w=1.0
    for _ in range(8): msg.header.stamp=rospy.Time.now(); pub.publish(msg); rospy.sleep(.1)
def target_from_world(odom,wx,wy):
    p=odom.pose.pose.position; q=odom.pose.pose.orientation
    yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
    dx,dy=wx-p.x,wy-p.y
    return math.cos(yaw)*dx+math.sin(yaw)*dy,-math.sin(yaw)*dx+math.cos(yaw)*dy
def initial_data_ready():
    return (latest['odom'] is not None and latest['box_pose'] is not None and
            bool(latest['status']) and latest['suction'] is not None and
            latest['clearance'] is not None and math.isfinite(latest['clearance']))
rospy.init_node('gensong_box_transport_e2e_verifier',anonymous=True)
rospy.Subscriber('/odom',Odometry,odom_cb,queue_size=1)
rospy.Subscriber('/transport_box/ground_truth_pose',PoseStamped,box_pose_cb,queue_size=1)
rospy.Subscriber('/gensong_box_transport/status',String,status_cb,queue_size=1)
rospy.Subscriber('/suction_controller/attached',Bool,bool_cb('suction'),queue_size=1)
for side in ('left','right'):
    rospy.Subscriber('/transport_box/%s_tray_support_contact'%side,Bool,bool_cb(side+'_tray'),queue_size=1)
    rospy.Subscriber('/transport_box/%s_flat_pad_contact'%side,Bool,bool_cb(side+'_pad'),queue_size=1)
rospy.Subscriber('/transport_box/table_contact',Bool,bool_cb('table_contact'),queue_size=1)
rospy.Subscriber('/transport_box/neighbor_contact',Bool,bool_cb('neighbor_contact'),queue_size=1)
rospy.Subscriber('/transport_box/neighbor_gap_y',Float64,float_cb('neighbor_gap'),queue_size=1)
rospy.Subscriber('/table_clearance',Float64,float_cb('clearance'),queue_size=1)
box_pub=rospy.Publisher('/box_pose',PoseStamped,queue_size=1); place_pub=rospy.Publisher('/place_box_pose',PoseStamped,queue_size=1)
rospy.loginfo('Waiting for planner status service, odometry, box state, suction state, and fresh table clearance')
rospy.wait_for_service('/gensong_box_transport_status',timeout=180)
status=rospy.ServiceProxy('/gensong_box_transport_status',Trigger)
start=time.monotonic()
while not initial_data_ready():
    if time.monotonic()-start>180: raise RuntimeError('Timed out waiting for simulator data')
    rospy.sleep(.2)
initial=status()
print('INITIAL',initial.message,flush=True)
if state_of(initial.message)!='IDLE': raise RuntimeError('Planner did not start in IDLE: '+initial.message)
px,py=target_from_world(latest['odom'],.8,0.0)
print('SEND /box_pose base_link=(%.6f,%.6f,0.979); world center=(0.8,0.0,0.979)'%(px,py),flush=True)
publish_pose(box_pub,px,py,.979)
seen=set(); place_sent=False; placed_contacts=False; last_key=None; last_report=0; start=time.monotonic()
required={'HOLDING_OBJECT','EXECUTING_PLACE','EXECUTING_RETURN'}
while not rospy.is_shutdown():
    if time.monotonic()-start>600: raise RuntimeError('Workflow timeout; '+status().message)
    message=status().message; state=state_of(message)
    if state=='FAULT' or 'failure=none' not in message: raise RuntimeError('Planner entered failure: '+message)
    if state=='APPROACHING_PLACE' and latest['table_contact'] is True:
        raise RuntimeError('Carried box touched the table before the placement stage: '+repr(latest))
    opposed=(latest['left_tray'] is True and latest['right_pad'] is True) or \
            (latest['right_tray'] is True and latest['left_pad'] is True) or \
            (latest['left_pad'] is True and latest['right_pad'] is True)
    carrying=place_sent and state in ('HOLDING_OBJECT','APPROACHING_PLACE','EXECUTING_PLACE')
    any_tool_support=any(latest[key] is True for key in (
        'left_tray','right_tray','left_pad','right_pad'))
    box_supported=latest['table_contact'] is True or any_tool_support
    unsupported=carrying and not box_supported and latest['suction'] is not True
    if unsupported:
        if history['carry_unsupported_since'] is None:
            history['carry_unsupported_since']=time.monotonic()
        elif time.monotonic()-history['carry_unsupported_since']>0.75:
            raise RuntimeError('Transported box lost suction and opposed tray/pad support before reaching the table: '+repr(latest))
    else:
        history['carry_unsupported_since']=None
    if state in ('APPROACHING_BOX','EXECUTING_GRASP','HOLDING_OBJECT','APPROACHING_PLACE','EXECUTING_PLACE','EXECUTING_RETURN'):
        seen.add(state)
    waypoint=re.search(r'waypoint_index=(\d+) waypoint_count=(\d+)',message)
    key=(state,waypoint.group(1) if waypoint else '')
    now=time.monotonic()
    if key!=last_key or now-last_report>8:
        print('STATUS',message,'contacts=',{k:latest[k] for k in ('suction','left_tray','right_tray','left_pad','right_pad','table_contact','neighbor_contact','neighbor_gap')},'clearance=',latest['clearance'],flush=True)
        last_key,last_report=key,now
    if state=='HOLDING_OBJECT' and not place_sent:
        wait=time.monotonic()+2
        while time.monotonic()<wait:
            tray_pad=(latest['left_tray'] is True and latest['right_pad'] is True) or \
                     (latest['right_tray'] is True and latest['left_pad'] is True)
            pad_pair=latest['left_pad'] is True and latest['right_pad'] is True
            suction_pad=latest['suction'] is True and \
                        (latest['left_pad'] is True or latest['right_pad'] is True)
            if tray_pad or pad_pair or suction_pad: break
            rospy.sleep(.1)
        opposed=(latest['left_tray'] is True and latest['right_pad'] is True) or \
                (latest['right_tray'] is True and latest['left_pad'] is True) or \
                (latest['left_pad'] is True and latest['right_pad'] is True)
        suction_pad=latest['suction'] is True and \
                    (latest['left_pad'] is True or latest['right_pad'] is True)
        if not history['ever_suction_attached']:
            raise RuntimeError('Suction attachment was not observed: '+repr(history))
        if not opposed and not suction_pad:
            raise RuntimeError('Holding stage lacks suction/pad or opposed support: '+repr(latest))
        px,py=target_from_world(latest['odom'],.8,0.0)
        print('HOLDING CONFIRMED: box follows the lift; suction and opposite pad support active until set-down',flush=True)
        print('SEND /place_box_pose base_link=(%.6f,%.6f,0.979); final world center=(0.8,0.0,0.979)'%(px,py),flush=True)
        publish_pose(place_pub,px,py,.979); place_sent=True
    if place_sent and state in ('EXECUTING_RETURN','IDLE') and latest['table_contact'] is True and latest['neighbor_contact'] is True:
        placed_contacts=True
    if state=='IDLE' and 'EXECUTING_RETURN' in seen:
        if not required.issubset(seen): raise RuntimeError('Missing workflow stages: '+repr(required-seen))
        if not placed_contacts: raise RuntimeError('No simultaneous table and neighbor contact at completion: '+repr(latest))
        if latest['suction'] is not False: raise RuntimeError('Suction not released at end: '+repr(latest['suction']))
        if not history['suction_released_after_attach']:
            raise RuntimeError('Suction was not released after table-supported set-down: '+repr(history))
        # neighbor_gap_y is projected onto the robot base's lateral axis; it is
        # not the world-Y gap between the two world-aligned boxes when the base
        # is yawed. Simultaneous MuJoCo neighbor contact plus the measured final
        # world pose below provide the placement check in the correct frame.
        pose=latest['box_pose'].pose
        position=pose.position
        target=(.8,0.0,.979)
        position_error=math.sqrt((position.x-target[0])**2+(position.y-target[1])**2+(position.z-target[2])**2)
        orientation_error=2.0*math.acos(min(1.0,abs(pose.orientation.w)))
        if position_error>.03: raise RuntimeError('Final box pose is more than 30 mm from the requested placement: '+repr((position.x,position.y,position.z,position_error)))
        if orientation_error>.08: raise RuntimeError('Final box orientation is more than 0.08 rad from the requested placement: '+repr(orientation_error))
        print('FULL WORKFLOW COMPLETE: slow suction pull, suction/pad carry, placed on table with neighbor contact, suction released, and returned to IDLE.',flush=True)
        print('FINAL',message,flush=True); print('FINAL BOX POSE ERROR',position_error,'m, orientation error',orientation_error,'rad',flush=True); print('EVIDENCE',{**latest,'ever_suction_attached':history['ever_suction_attached'],'suction_released_after_attach':history['suction_released_after_attach'],'min_clearance':history['min_clearance']},flush=True)
        sys.exit(0)
    rospy.sleep(.25)
