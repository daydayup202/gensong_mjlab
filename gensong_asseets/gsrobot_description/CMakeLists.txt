cmake_minimum_required(VERSION 3.0.2)
project(gsrobot_description)

find_package(catkin REQUIRED)

catkin_package()

install(DIRECTORY urdf meshes mjcf
  DESTINATION share/${PROJECT_NAME}
)

install(FILES table-2000x1000x750.obj
  DESTINATION share/${PROJECT_NAME}
)

install(FILES box-399x298x230.obj
  DESTINATION share/${PROJECT_NAME}
)
